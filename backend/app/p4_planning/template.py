"""DFD 4.0 template: role sequence and slot lengths (Table 3.5 plan checks, reference profile).

An approved reference profile gives the role order, the median slot length per role section and the cut
frequency; without one the channel template of ``templates.json`` is used. Lengths are scaled to the brief's
target length so that the total stays within the ±10% plan check.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

from app.core.rules import Settings, load_settings


@dataclass(frozen=True)
class SlotSpec:
    sequence_index: int
    role: str
    order_index: int  # position inside the sequence
    duration: float
    min_sec: float
    max_sec: float
    beat: str | None = None  # the concept's story beat of this slot's sequence (templates.json concepts)
    rank_role: str | None = None  # role whose score ranks the candidates (payoff_first hook: climax)
    callback_of: int | None = None  # payoff_first: this slot repeats the clip of that slot (code fills it)
    callback_distinct: bool = False  # callback only_when_short (Ç-58): kept only for a short library
    # (selection.callback_if_short), and then another part of that clip
    number: int | None = None  # three_reasons: the beat's number (its headline starts with it)
    end_cut: float | None = None  # last closing slot: seconds the end card covers (0 = none); else None
    source_audio: bool = False  # the slot plays the clip's own sound (concept source_audio_roles)

    @property
    def score_role(self) -> str:
        return self.rank_role or self.role

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Template:
    source: str  # "profile:<id>", "goal:<goal>/..." or "channel:<name>"; " (profile:<id> structure rejected: why)"
    roles: list[str]  # one entry per sequence
    slots: list[SlotSpec]
    target_sec: float
    notes: list[str]
    grid: dict | None = None  # PQ-7: the audio cut grid the slot lengths were snapped to (audio/grid.py)

    @property
    def total(self) -> float:
        return round(sum(s.duration for s in self.slots), 3)

    def as_dict(self) -> dict:
        return {"source": self.source, "roles": self.roles, "target_sec": self.target_sec, "total_sec": self.total,
                "slots": [s.as_dict() for s in self.slots], "notes": self.notes,
                **({"grid": self.grid} if self.grid else {})}


def _clip_limits() -> tuple[float, float]:
    d = load_settings("clip_rules").get("duration")
    return float(d["min_sec"]), float(d["max_sec"])


def _split(section_sec: float, n: int, lo: float, hi: float) -> int:
    """Smallest change to n so that every slot of the section lies inside the clip limits."""
    n = max(1, n)
    while section_sec / n > hi:
        n += 1
    while n > 1 and section_sec / n < lo:
        n -= 1
    return n


def role_max_sec(role: str, tcfg: Settings) -> float:
    """The longest slot of a role in the channel template (default_slot_range_sec); an unknown role gets the longest."""
    ranges: dict[str, list[float]] = tcfg.get("default_slot_range_sec")
    return float(ranges[role][1]) if role in ranges else max(float(r[1]) for r in ranges.values())


def from_profile(profile_id: int, role_sequence: list[str], slot_durations: list[float], cut_frequency: float | None,
                 target_sec: float, tcfg: Settings | None = None) -> Template:
    """T3.5: the approved profile's role order and section lengths, scaled to the target.

    Each section is cut by the profile's cut frequency and, since templates.json 2.14 (profile_validity
    cap_to_role_range), into enough slots that none exceeds its role's default_slot_range_sec maximum, as the channel
    template does; before, only the 8 s clip limit split a section."""
    tcfg = tcfg or load_settings("templates")
    lo, hi = _clip_limits()
    tol = float(tcfg.get("profile_slot_tolerance"))
    cap = bool(tcfg.get("profile_validity")["cap_to_role_range"]) if "profile_validity" in tcfg.items else False
    total = sum(slot_durations) or 1.0
    factor = target_sec / total
    slots: list[SlotSpec] = []
    notes = [f"profile slot lengths scaled by {factor:.3f} to the {target_sec:g} s target"]
    for si, (role, sec) in enumerate(zip(role_sequence, slot_durations, strict=True)):
        section = sec * factor
        rhi = min(hi, role_max_sec(role, tcfg)) if cap else hi
        n = round(section * cut_frequency / 10) if cut_frequency else 1
        n = _split(section, max(n, math.ceil(section / rhi - 1e-9)), lo, rhi)
        d = round(section / n, 3)
        for oi in range(n):
            slots.append(SlotSpec(si, role, oi, d, round(max(lo, d * (1 - tol)), 3),
                                  round(min(rhi, d * (1 + tol)), 3)))
    return Template(f"profile:{profile_id}", list(role_sequence), slots, float(target_sec), notes)


def profile_problem(role_sequence: list[str], slot_durations: list[float], cut_frequency: float | None,
                    target_sec: float, tcfg: Settings | None = None) -> str | None:
    """Why an approved profile's structure cannot make an ad template (templates.json profile_validity), else None.

    A single take (cut_frequency missing or not above min_cut_frequency), a missing hook or closing role, fewer
    slots than ceil(target / the longest default_slot_range_sec maximum), or a slot over its role's maximum. The
    caller then builds the structure from the goal or channel template."""
    tcfg = tcfg or load_settings("templates")
    if "profile_validity" not in tcfg.items:
        return None
    pv = tcfg.get("profile_validity")
    if not role_sequence or len(role_sequence) != len(slot_durations or []):
        return "the role sequence and section lengths do not match"
    if cut_frequency is None or cut_frequency <= float(pv["min_cut_frequency"]):
        return f"cut frequency {cut_frequency} is a single take, not an edit"
    missing = [r for r in pv["require_roles"] if r not in role_sequence]
    if missing:
        return f"no {' or '.join(missing)} role in {list(role_sequence)}"
    t = from_profile(0, role_sequence, slot_durations, cut_frequency, target_sec, tcfg)
    ranges: dict[str, list[float]] = tcfg.get("default_slot_range_sec")
    need = math.ceil(target_sec / max(float(r[1]) for r in ranges.values()) - 1e-9)
    if len(t.slots) < need:
        return f"{len(t.slots)} slots for {target_sec:g} s (at least {need})"
    long = [s for s in t.slots if s.duration > role_max_sec(s.role, tcfg) + 1e-6]
    if long:
        return f"a {long[0].role} slot of {long[0].duration:g} s (at most {role_max_sec(long[0].role, tcfg):g} s)"
    return None


def goal_structure(goal: str | None, tcfg: Settings | None = None) -> dict | None:
    tcfg = tcfg or load_settings("templates")
    gs = tcfg.get("goal_structures") if "goal_structures" in tcfg.items else {}
    return gs.get(goal) if goal else None


def pacing_options(goal: str | None, tcfg: Settings | None = None) -> list[str]:
    """Pacing variants allowed for a goal; the default variant first."""
    g = goal_structure(goal, tcfg)
    if not g:
        return []
    opts = list(g["pacing_variants"])
    d = g.get("default_pacing")
    return [d, *[o for o in opts if o != d]] if d in opts else opts


def concept_def(name: str | None, tcfg: Settings | None = None) -> dict | None:
    """One concept from templates.json concepts: role order, shares, beats, hook angles and clip needs."""
    tcfg = tcfg or load_settings("templates")
    cs = tcfg.get("concepts") if "concepts" in tcfg.items else {}
    return cs.get(name) if name else None


def payoff_role(cdef: dict | None, tcfg: Settings | None = None) -> str | None:
    """templates.json shot_rhythm payoff_role (G3), unless the concept's rhythm names its own (null = none)."""
    tcfg = tcfg or load_settings("templates")
    if "shot_rhythm" not in tcfg.items:
        return None
    crh = (cdef or {}).get("rhythm") or {}
    return crh["payoff_role"] if "payoff_role" in crh else tcfg.get("shot_rhythm").get("payoff_role")


def run_slots(si: int, section: float, rlo: float, rhi: float, tol: float) -> list[SlotSpec]:
    """Cut a run role into the fewest shots of at most ``rhi`` (templates.json shot_rhythm run_shot_sec, G3).

    Each shot is at least ``rlo`` long and every slot's range stays inside [rlo, rhi]."""
    n = _split(section, math.ceil(section / rhi - 1e-9), rlo, rhi)
    d = round(section / n, 3)
    lo_, hi_ = round(max(rlo, d * (1 - tol)), 3), round(min(rhi, d * (1 + tol)), 3)
    return [SlotSpec(si, "", oi, d, min(lo_, d), max(hi_, d)) for oi in range(n)]


def payoff_split(section: float, plo: float, phi: float, clip_lo: float) -> tuple[float, float]:
    """Split a payoff section into (held payoff seconds, seconds left for the shots before it) for G3.

    A section up to ``phi`` is one payoff shot. A longer one holds ``phi`` and cuts the rest before it. When that
    rest would be shorter than a clip (``clip_lo``), it holds the section less one clip if that is still at least
    ``plo``; otherwise it holds ``phi`` and the caller gives the short rest to the slot before."""
    if section <= phi + 1e-9:
        return round(section, 3), 0.0
    if section - phi >= clip_lo - 1e-9:
        return phi, round(section - phi, 3)
    if section - clip_lo >= plo - 1e-9:
        return round(section - clip_lo, 3), clip_lo
    return phi, round(section - phi, 3)


def payoff_slot(si: int, role: str, oi: int, d: float, plo: float, phi: float, lo: float, hi: float,
                tol: float) -> SlotSpec:
    """The held payoff slot: its range is [plo, phi] around ``d`` (wider only when the section forces it)."""
    mn = max(plo, d * (1 - tol)) if d >= plo else max(lo, d * (1 - tol))
    mx = min(phi, d * (1 + tol)) if d <= phi else min(hi, d)
    return SlotSpec(si, role, oi, d, round(min(mn, d), 3), round(max(mx, d), 3))


def from_goal(goal: str, pacing: str, target_sec: float, tcfg: Settings | None = None,
              concept: str | None = None) -> Template:
    """Goal-adaptive template: role order and shares from ``goal_structures``.

    Each role section is cut into the fewest slots no longer than the pacing variant's maximum shot length, inside
    the 1–8 s clip limits. The slot range is d × (1 ± profile_slot_tolerance), the same rule as for an approved
    reference profile; the last slot absorbs the rounding so the total equals the target. With ``concept``
    (templates.json concepts), the concept's role order, shares and beats replace the goal's; the goal's pacing
    variants stay unless the concept names its own pacing_variants."""
    tcfg = tcfg or load_settings("templates")
    g = goal_structure(goal, tcfg)
    if g is None:
        raise ValueError(f"no goal structure for goal '{goal}'")
    variants = tcfg.get("pacing_variants")
    cdef = concept_def(concept, tcfg) if concept else None
    if concept and cdef is None:
        raise ValueError(f"unknown concept '{concept}'")
    if cdef is not None and goal not in cdef["goals"]:
        raise ValueError(f"concept '{concept}' is not made for goal '{goal}' ({cdef['goals']})")
    allowed = concept_pacing(cdef) or g["pacing_variants"]
    if pacing not in allowed or pacing not in variants:
        raise ValueError(f"pacing '{pacing}' is not allowed for goal '{goal}'"
                         + (f" with concept '{concept}'" if concept_pacing(cdef) else "") + f" ({allowed})")
    shot = variants[pacing]["max_shot_sec"]
    lo, hi = _clip_limits()
    tol = float(tcfg.get("profile_slot_tolerance"))
    src = cdef or g
    roles = list(src["role_sequence"])
    share = {r: float(src["role_share"][r]) for r in roles}
    wsum = sum(share.values())
    rh = tcfg.get("shot_rhythm") if "shot_rhythm" in tcfg.items else None
    crh = (cdef or {}).get("rhythm") or {}
    run_roles = set(crh.get("run_roles") or []) if rh else set()
    payoff = payoff_role(cdef, tcfg)
    slots: list[SlotSpec] = []
    for si, role in enumerate(roles):
        section = target_sec * share[role] / wsum
        if role in run_roles:  # templates.json 2.8 shot_rhythm (G3): the instruction or list run, one verb per shot
            slots += [replace(x, role=role) for x in run_slots(si, section, *rh["run_shot_sec"], tol)]
            continue
        held = None
        if role == payoff:  # G3: the payoff is held payoff_shot_sec; the rest of the section is cut before it
            held, section = payoff_split(section, *rh["payoff_shot_sec"], lo)
            if 1e-6 < section < lo - 1e-9:  # a rest too short for a shot is spread over the section before
                prev = [k for k, x in enumerate(slots) if slots and x.sequence_index == slots[-1].sequence_index]
                if prev and slots[-1].role not in run_roles:
                    add = section / len(prev)
                    for k in prev:
                        p = slots[k]
                        d = round(p.duration + add, 3)
                        slots[k] = replace(p, duration=d, max_sec=round(max(p.max_sec, min(hi, d * (1 + tol))), 3))
                else:
                    held = round(held + section, 3)
                section = 0.0
        oi = 0
        if section > 1e-6:
            n = _split(section, math.ceil(section / float(shot[role]) - 1e-9), lo, hi)
            d = round(section / n, 3)
            for oi in range(n):
                slots.append(SlotSpec(si, role, oi, d, round(max(lo, d * (1 - tol)), 3),
                                      round(min(hi, d * (1 + tol)), 3)))
            oi = n
        if held is not None:
            slots.append(payoff_slot(si, role, oi, held, *rh["payoff_shot_sec"], lo, hi, tol))
    rest = round(float(target_sec) - sum(s.duration for s in slots), 3)
    if slots and rest:
        s = slots[-1]
        slots[-1] = replace(s, duration=round(s.duration + rest, 3))
    notes = [f"goal '{goal}' structure with '{pacing}' pacing: {len(slots)} slots, "
             f"mean shot {target_sec / len(slots):.2f} s"]
    if cdef is None:
        return Template(f"goal:{goal}/{pacing}", roles, slots, float(target_sec), notes)
    notes.append(f"concept '{concept}': role order {roles}")
    return Template(f"goal:{goal}/{pacing}/concept:{concept}", roles, with_beats(slots, cdef), float(target_sec),
                    notes)


def concept_pacing(cdef: dict | None) -> list[str]:
    """The concept's own pacing variants (they replace the goal's), else []."""
    return list((cdef or {}).get("pacing_variants") or [])


def pacing_for(goal: str, pacing: str | None, concept: str | None, tcfg: Settings | None = None) -> str | None:
    """The pacing variant a plan is built with: the chosen one when the goal (or the concept's own list) allows it,
    else the first allowed (the concept's own variant replaces a goal variant chosen before the concept was)."""
    own = concept_pacing(concept_def(concept, tcfg) if concept else None)
    opts = own or pacing_options(goal, tcfg)
    return pacing if pacing in opts else (opts[0] if opts else None)


def bumper(goal: str, target_sec: float, bcfg: dict, concept: str | None = None,
           tcfg: Settings | None = None) -> Template:
    """The short bumper cutdown hook -> climax -> closing (templates.json cutdowns.bumper).

    The closing takes closing_min_sec, which grid_template raises to the spoken call to action (closing_cta); hook
    and climax share the rest by ``shares``. Ranges are d x (1 +- profile_slot_tolerance) inside the clip limits. The
    concept's beat names carry over; voiceover and text roles are the bumper's own, with no numbers and no
    callback."""
    tcfg = tcfg or load_settings("templates")
    tol = float(tcfg.get("profile_slot_tolerance"))
    lo, hi = _clip_limits()
    close = float(bcfg["closing_min_sec"])
    rest = float(target_sec) - close
    sh = bcfg["shares"]
    lengths = {"hook": round(rest * sh["hook"] / (sh["hook"] + sh["climax"]), 3)}
    lengths["climax"] = round(rest - lengths["hook"], 3)
    lengths["closing"] = round(float(target_sec) - lengths["hook"] - lengths["climax"], 3)
    beats = (concept_def(concept, tcfg) or {}).get("beats", {}) if concept else {}
    slots = [SlotSpec(si, r, 0, lengths[r], round(max(lo, lengths[r] * (1 - tol)), 3),
                      round(min(hi, lengths[r] * (1 + tol)), 3), beat=(beats.get(r) or {}).get("beat"))
             for si, r in enumerate(bcfg["roles"])]
    src = f"goal:{goal}/bumper" + (f"/concept:{concept}" if concept else "")
    return Template(src, list(bcfg["roles"]), slots, float(target_sec),
                    [f"bumper cutdown {target_sec:g} s: {' -> '.join(bcfg['roles'])}"])


def concept_of(template: Template) -> str | None:
    """The concept a goal template was built with (``goal:<goal>/<pacing>/concept:<name>``), else None."""
    head, _, name = template.source.split(" (", 1)[0].partition("/concept:")  # " (profile:<id> ... rejected ...)"
    return name or None if head.startswith("goal:") else None


def with_beats(slots: list[SlotSpec], cdef: dict) -> list[SlotSpec]:
    """Concept beats on the slots: each slot carries its sequence's beat; three_reasons numbers its
    numbered sequences 1, 2, 3; payoff_first ranks the hook by the climax role and makes the climax sequence's last
    slot the callback of the hook (the same clip, filled by code)."""
    beats = cdef.get("beats", {})
    numbered = list(cdef.get("numbered") or [])
    by_slot = cdef.get("numbered_by") == "slot"  # each slot of the numbered roles is one step
    step = {i: k + 1 for k, i in enumerate(i for i, s in enumerate(slots) if s.role in numbered)} if by_slot else {}
    cb = cdef.get("callback") or {}
    roles = [s.role for s in slots]
    cb_slot = (len(roles) - 1 - roles[::-1].index(cb["role"])) if cb and cb["role"] in roles else None
    cb_of = roles.index(cb["of_role"]) if cb and cb["of_role"] in roles else None
    out = []
    for i, s in enumerate(slots):
        out.append(replace(
            s, beat=(beats.get(s.role) or {}).get("beat"),
            number=step.get(i) if by_slot else numbered.index(s.role) + 1 if s.role in numbered else None,
            rank_role=cb.get("rank_by") if cb and i == cb_of else None,
            callback_of=cb_of if i == cb_slot and cb_of is not None else None,
            callback_distinct=bool(cb.get("only_when_short")) and i == cb_slot and cb_of is not None,
            source_audio=s.role in (cdef.get("source_audio_roles") or [])))
    return out


def with_lengths(template: Template, lengths: list[float], grid: dict | None = None,
                 note: str | None = None) -> Template:
    """The template with new slot lengths (each inside its slot range; PQ-7 cut grid) and the grid it was
    snapped to."""
    slots = [replace(s, duration=round(d, 3)) for s, d in zip(template.slots, lengths, strict=True)]
    return replace(template, slots=slots, notes=[*template.notes, *([note] if note else [])], grid=grid)


def snap_bars(lengths: list[float], roles: list[str], ranges: list[tuple[float, float]], grid: dict,
              bar_roles: list[str], max_shift_beats: int, last_of: set[str] | frozenset = frozenset()
              ) -> tuple[list[float], list[dict]]:
    """Move the cut into each role of templates.json beat_grid.bar_roles onto the nearest bar of the grid.

    A bar is a multiple of beats_per_bar beats from the grid offset; the audio module puts the music's downbeats
    there. The cut moves at most ``max_shift_beats`` whole beats. The slots before the cut (back to the video start
    or the previous bar cut) take the move one beat at a time, nearest first, and the slots after it give it back the
    same way, each inside its (min, max) range, so every cut stays on its beat and the video length is unchanged. A
    cut with no reachable bar keeps its beat. Returns (lengths, one report per role: {role, cut, from, to} or
    {role, cut, at, kept: reason})."""
    out = [float(x) for x in lengths]
    step, off = grid["beat_sec"], grid.get("offset", 0.0)
    bar = step * grid.get("beats_per_bar", 4)
    rep: list[dict] = []
    # G3: the climax cut is the cut into the held payoff, the last slot of the payoff role
    # (``last_of``); other roles cut on their first slot
    def first(r: str) -> int | None:
        idx = [i for i, x in enumerate(roles) if x == r]
        return (idx[-1] if r in last_of else idx[0]) if idx else None

    todo = sorted({j for r in bar_roles if (j := first(r))}, key=lambda j: j)
    role_of = {j: roles[j] for j in todo}
    fixed = 0  # slots before this index are left alone (before the previous bar cut)

    def spread(lens: list[float], idx: list[int], beats: int) -> bool:
        """Add ``beats`` (negative: take) whole beats to the slots ``idx`` (nearest first), inside their ranges."""
        sign = 1 if beats > 0 else -1
        for _ in range(abs(beats)):
            k = next((i for i in idx if ranges[i][0] - 1e-6 <= lens[i] + sign * step <= ranges[i][1] + 1e-6), None)
            if k is None:
                return False
            lens[k] = round(lens[k] + sign * step, 6)
        return True

    for j in todo:
        t = sum(out[:j])
        k0 = round((t - off) / bar)
        cands = sorted((off + k * bar for k in (k0 - 1, k0, k0 + 1)), key=lambda x: (abs(x - t), x))
        done = None
        for x in cands:
            n = round((x - t) / step)
            if abs(n) > max_shift_beats:
                continue
            trial = list(out)
            if n == 0 or (spread(trial, list(range(j - 1, fixed - 1, -1)), n)
                          and spread(trial, list(range(j, len(trial))), -n)):
                done = (x, trial)
                break
        if done is None:
            rep.append({"role": role_of[j], "cut": j, "at": round(t, 3), "kept": "no bar inside the slot ranges"})
            continue
        x, trial = done
        total = sum(out)
        out = [round(v, 3) for v in trial]
        out[-1] = round(total - sum(out[:-1]), 3)  # the video length stays exactly
        fixed = j
        rep.append({"role": role_of[j], "cut": j, "from": round(t, 3), "to": round(x, 3)})
    return out, rep


def with_closing_room(template: Template, need: float | None, step: float | None = None) -> Template:
    """Make the last closing slot last at least ``need`` seconds for the spoken call to action (closing_cta, PQ-11).

    When ``step`` is given the length is rounded up to whole beats of the cut grid, so the video ends on a beat. The
    extra length comes from the slots before it, nearest first, each down to its min_sec. The slot's min_sec (and
    max_sec when shorter) becomes that length, so the cut grid snap (snap_lengths) keeps that room on a beat."""
    if need is None or not template.slots or template.slots[-1].role != "closing":
        return template
    if step:
        need = math.ceil(need / step - 1e-6) * step
    last = template.slots[-1]
    lengths = [s.duration for s in template.slots]
    extra = max(0.0, need - last.duration)
    if extra <= 1e-9 and last.min_sec >= need - 1e-6:
        return template
    lengths[-1] += extra
    for i in range(len(lengths) - 2, -1, -1):
        if extra <= 1e-9:
            break
        take = min(extra, max(0.0, lengths[i] - template.slots[i].min_sec))
        lengths[i] -= take
        extra -= take
    lengths[-1] -= max(0.0, extra)  # nothing left to take from: the video length stays
    slots = [replace(s, duration=round(d, 3)) for s, d in zip(template.slots, lengths, strict=True)]
    slots[-1] = replace(slots[-1], min_sec=round(max(last.min_sec, need), 3), max_sec=round(max(last.max_sec, need), 3))
    return replace(template, slots=slots,
                   notes=[*template.notes, f"last closing slot at least {need:.2f} s: the call to action is spoken "
                                           "as one phrase (closing_cta)"])


def with_end_cut(template: Template, cut_of: Callable[[float], float]) -> Template:
    """The last slot's end-card cut (render: min(end card sec, closing length − min_clip_sec)); ``cut_of`` maps the
    slot length to the cut (0 = no end card)."""
    if not template.slots or template.slots[-1].role != "closing":
        return template
    s = template.slots[-1]
    return replace(template, slots=[*template.slots[:-1], replace(s, end_cut=round(cut_of(s.duration), 3))])


def from_dict(d: dict) -> Template:
    """A template stored in plan_meta.template (as_dict) back as a Template."""
    names = set(SlotSpec.__dataclass_fields__)
    return Template(d["source"], list(d["roles"]), [SlotSpec(**{k: v for k, v in s.items() if k in names})
                                                    for s in d["slots"]], float(d["target_sec"]), list(d["notes"]),
                    d.get("grid"))


def from_channel(channel: str, target_sec: float, tcfg: Settings | None = None) -> Template:
    """Default template: one slot per role, lengths shared by ``default_role_share`` and kept inside
    ``default_slot_range_sec``; extra slots go to the extendable roles if the target is longer than the ranges."""
    tcfg = tcfg or load_settings("templates")
    lo_clip, hi_clip = _clip_limits()
    roles: list[str] = list(tcfg.get("default_role_sequence"))
    ranges: dict[str, list[float]] = tcfg.get("default_slot_range_sec")
    share: dict[str, float] = tcfg.get("default_role_share")
    extendable: list[str] = tcfg.get("extendable_roles")
    notes: list[str] = []

    # per-role slot lists, start with one slot per role
    counts = {r: 1 for r in roles}
    while sum(counts[r] * ranges[r][1] for r in roles) < target_sec:
        r = min(extendable, key=lambda x: counts[x])  # alternate between extendable roles
        counts[r] += 1
    # drop roles if even their minimums exceed the target (very short videos): keep hook, feature, closing first
    while sum(counts[r] * ranges[r][0] for r in roles) > target_sec and len(roles) > 2:
        drop = next((r for r in ("establishing", "usage", "climax", "feature") if r in roles), None)
        if drop is None:
            break
        roles.remove(drop)
        notes.append(f"role '{drop}' left out: the minimum slot lengths exceed the {target_sec:g} s target")

    weights = {r: share[r] for r in roles}
    wsum = sum(weights.values())
    alloc = {r: target_sec * weights[r] / wsum for r in roles}
    # water-filling: clamp to [count*min, count*max] and redistribute the remainder
    fixed: dict[str, float] = {}
    for _ in range(len(roles) + 1):
        free = [r for r in roles if r not in fixed]
        rest = target_sec - sum(fixed.values())
        fw = sum(weights[r] for r in free) or 1.0
        changed = False
        for r in free:
            a = rest * weights[r] / fw
            lo, hi = counts[r] * ranges[r][0], counts[r] * ranges[r][1]
            if a < lo or a > hi:
                fixed[r] = min(max(a, lo), hi)
                changed = True
        if not changed:
            for r in free:
                alloc[r] = rest * weights[r] / fw
            break
    alloc.update(fixed)

    slots: list[SlotSpec] = []
    for si, r in enumerate(roles):
        n = counts[r]
        d = round(alloc[r] / n, 3)
        lo, hi = max(lo_clip, ranges[r][0]), min(hi_clip, ranges[r][1])
        for oi in range(n):
            slots.append(SlotSpec(si, r, oi, d, lo, hi))
    return Template(f"channel:{channel}", roles, slots, float(target_sec), notes)


def with_fixed(template: Template, fixed: dict[int, float]) -> Template:
    """Pinned slots (brand-kit intro/outro) last at most their clip's length; the freed seconds go to the
    other slots in proportion to their length, each kept within its range, so the total stays on target."""
    slots = list(template.slots)
    notes = list(template.notes)
    free = 0.0
    for i, length in fixed.items():
        s = slots[i]
        if length < s.duration:
            d = round(length, 3)
            free += s.duration - d
            slots[i] = replace(s, duration=d, min_sec=min(s.min_sec, d))
            notes.append(f"slot {i + 1} pinned to a {d:g} s clip; {s.duration - d:.2f} s given to the other slots")
    others = [i for i in range(len(slots)) if i not in fixed]
    for _ in range(len(others) + 1):
        open_ = [i for i in others if slots[i].duration < slots[i].max_sec - 1e-6]
        if free <= 1e-6 or not open_:
            break
        tot = sum(slots[i].duration for i in open_)
        given = 0.0
        for i in open_:
            s = slots[i]
            add = min(free * s.duration / tot, s.max_sec - s.duration)
            slots[i] = replace(s, duration=round(s.duration + add, 3))
            given += add
        free -= given
    return replace(template, slots=slots, notes=notes)
