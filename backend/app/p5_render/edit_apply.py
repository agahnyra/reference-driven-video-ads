"""The resolved edit plan (edit_tools.py) turned into render instructions (spec: F3x design §17.3–§17.10).

Code decides every time and position: a treatment's `at` becomes a moment inside the slot (the clip's observed moment,
a beat, the middle, …), speed and freeze treatments become source pieces that keep the slot's planned output length
inside the clip (T3.5 rule 2), zooms happen about the measured focus point, and impacts, pulses and transition effects
are placed on the output timeline. Pure functions; the drawing of callouts lives in callouts.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from app.p5_render.edit_tools import EditPlan, Treatment
from app.p5_render.effects import (
    Hit,
    Piece,
    Window,
    ZoomPlan,
    flash_chain,
    freeze_pieces,
    head_ramp_pieces,
    look_chain,
    motion_chain,
    ramp_pieces,
    slow_pieces,
    speed_pieces,
    window_chain,
    xfade_name,
)

RETIMING = ("speed", "slow_mo", "freeze")


@dataclass
class SlotIn:
    """What code knows about one slot before retiming."""
    role: str
    length: float  # planned output length
    out_start: float
    in_point: float
    room: float  # source seconds available after in_point inside the clip and the media (rule 2)
    anchors: dict[str, float]  # observed moments (source seconds) of the clip's features (R8 at_sec)
    evidence_features: list[str]
    focus: tuple[float, float]  # measured focus point, share of the framed picture
    first: bool = False
    peak: float | None = None  # PQ-6: emphasis moment (slot seconds), the action peak on a beat
    peak_why: str = ""
    natural_speed: bool = False  # the speaker's sentences play at natural speed (no retiming)


@dataclass
class SlotOut:
    core: list[Piece] = field(default_factory=list)  # retiming pieces in slot time (no handles)
    consumed: float = 0.0  # source seconds used by the slot
    kb: dict | None = None
    punches: list[tuple[float, float, float]] = field(default_factory=list)  # slot time
    holds: list[tuple[float, float, float]] = field(default_factory=list)  # freeze zoom (a, b, zoom), slot time
    hits: list[Hit] = field(default_factory=list)  # output time
    flashes: list[tuple[float, float, float]] = field(default_factory=list)  # output time
    callouts: list[dict] = field(default_factory=list)  # {shape, label, start, end} output time
    headline: dict | None = None
    applied: list[dict] = field(default_factory=list)  # edit report rows (R8)


def moment(at: str, s: SlotIn, need: float, beats: list[float], mcfg: dict) -> tuple[float, str]:
    """Slot time of a treatment and how it was found. `need` = seconds the treatment lasts inside the slot."""
    guard = mcfg["edge_guard_sec"]
    latest = max(0.0, s.length - need - guard)

    def clamp(m: float) -> float:
        return round(min(max(m, 0.0 if s.first else min(guard, latest)), latest), 3)

    if at == "peak" and s.peak is not None:  # already placed by code inside the slot (pro_edit.emphasis_moment)
        return round(s.peak, 3), s.peak_why or "action peak"
    if at == "start":
        return clamp(0.0 if s.first else guard), "start"
    if at == "end":
        return clamp(latest), "end"
    if at == "beat":
        lo = s.out_start + mcfg["beat_min_share"] * s.length
        for b in beats:
            if lo <= b <= s.out_start + latest:
                return clamp(b - s.out_start), f"beat at {b:.2f} s"
        at = "evidence"
    if at == "evidence":
        feats = [f for f in s.evidence_features if f in s.anchors] + [f for f in s.anchors
                                                                     if f not in s.evidence_features]
        for f in feats:
            m = s.anchors[f] - s.in_point
            if (0.0 if s.first else guard) <= m <= latest:
                return clamp(m), f"observed {f} at {s.anchors[f]:.2f} s (R8)"
        at = mcfg["evidence_fallback"]
    return clamp((s.length - need) / 2), "middle"


def slot_plan(treatments: list[Treatment], s: SlotIn, beats: list[float], mcfg: dict) -> SlotOut:
    out = SlotOut(consumed=s.length)
    L = s.length
    for t in treatments:
        p, row = t.params, {"tool": t.tool, "params": t.params, "source": t.source, "notes": list(t.notes)}
        if s.natural_speed and t.tool in ("speed", "slow_mo", "freeze"):
            row["notes"].append("the speaker's sentences keep their natural speed (WP-A2 A3 source speech)")
            row["dropped"] = True
            out.applied.append(row)
            continue
        if t.tool == "speed":
            f = p["factor"]
            if L * f > s.room:
                f = round(s.room / L, 3)
                row["notes"].append(f"factor lowered to {f} to stay inside the clip (rule 2)")
            if f < mcfg["speed_min_factor"]:
                row["notes"].append(f"only ×{f} fits inside the clip; below ×{mcfg['speed_min_factor']}, dropped")
                row["dropped"] = True
                out.applied.append(row)
                continue
            out.core, out.consumed = speed_pieces(L, f)
            row["factor_used"] = f
        elif t.tool in ("slow_mo", "freeze"):
            m, how = moment(p["at"], s, p["sec"], beats, mcfg)
            if t.tool == "slow_mo":
                out.core, out.consumed = slow_pieces(L, m, p["sec"], p["factor"])
            else:
                out.core, out.consumed = freeze_pieces(L, m, p["sec"])
                if p["zoom"] > 0:
                    out.holds.append((m, m + p["sec"], p["zoom"]))
                out.flashes.append((s.out_start + m, -1.0, 0.0))  # amount filled by the caller (render cfg)
                if p["shape"] != "none" or p["label"]:
                    out.callouts.append({"shape": p["shape"] if p["shape"] != "none" else "ring",
                                         "label": p["label"], "start": s.out_start + m,
                                         "end": s.out_start + m + p["sec"], "draw_shape": p["shape"] != "none",
                                         "tool": "freeze"})
            row.update({"at_sec": m, "moment": how})
        elif t.tool == "punch_in":
            m, how = moment(p["at"], s, 0.0, beats, mcfg)
            out.punches.append((m, p["zoom"], p["ramp_sec"]))
            row.update({"at_sec": m, "moment": how, "focus": [round(v, 3) for v in s.focus]})
        elif t.tool == "ken_burns":
            out.kb = dict(p)
        elif t.tool == "impact":
            m, how = moment(p["at"], s, p["sec"], beats, mcfg)
            if s.first and m < mcfg["edge_guard_sec"]:  # the hook's first frame stays clean (H1)
                m, how = mcfg["edge_guard_sec"], how + " (after the first frame)"
            out.hits.append(Hit(round(s.out_start + m, 3), p["shake"], p["flash"], p["sec"]))
            row.update({"at_sec": m, "moment": how})
        elif t.tool == "callout":
            m, how = moment(p["at"], s, p["sec"], beats, mcfg)
            out.callouts.append({"shape": p["shape"], "label": p["label"], "start": s.out_start + m,
                                 "end": s.out_start + m + p["sec"], "draw_shape": True, "tool": "callout"})
            row.update({"at_sec": m, "moment": how, "focus": [round(v, 3) for v in s.focus]})
        elif t.tool == "headline":
            out.headline = dict(p)
        out.applied.append(row)
    if out.consumed > s.room + 1e-6:  # never leave the clip (rule 2)
        out.core, out.consumed = [], L
        out.applied.append({"tool": "retiming", "dropped": True, "notes": ["would leave the clip (rule 2)"]})
    return out


def ramp_targets(roles: list[str], lengths: list[float], statics: list[bool], speakers: list[int],
                 strong: list[tuple[float, str]], profile: str, fps: float, cfg: dict,
                 avoid: frozenset = frozenset()) -> tuple[dict[int, dict], list]:
    """Which slots ramp their speed into the cut that follows them.

    A cut into a climax (cfg into_roles) that lands on a music downbeat or accent (the audio beat grid, within
    accent_tol_frames) gets a ramp on the slot before it, unless that slot is a speaker slot (natural speed), a
    still picture (a ramp would not show), or shorter than min_slot_sec; at most max_per_video. Returns
    ({slot: cut info}, trace)."""
    if not cfg.get("enabled"):
        return {}, [{"why": "speed ramps off"}]
    if profile not in cfg["profiles"]:
        return {}, [{"why": f"profile {profile} does not ramp"}]
    tol = cfg["accent_tol_frames"] / fps
    starts = [round(sum(lengths[:k]), 3) for k in range(len(lengths))]
    out, trace = {}, []
    order = sorted((ci for ci in range(1, len(roles)) if roles[ci] in cfg["into_roles"]),
                   key=lambda ci: (cfg["into_roles"].index(roles[ci]), ci))  # the first-listed role first
    for ci in order:
        k, cut = (ci if cfg.get("position") == "head" else ci - 1), starts[ci]  # ramp out of the new shot
        hit = min(strong, key=lambda p: abs(p[0] - cut)) if strong else None
        row = {"slot": k, "into": ci, "cut": cut}
        on_accent = hit is not None and abs(hit[0] - cut) <= tol + 1e-6
        if not on_accent and cfg.get("require_accent", True):
            row["why"] = "the cut is not on a downbeat or accent" if strong else "no downbeats or accents (no grid)"
        elif k in speakers:
            row["why"] = "speaker slot: natural speed (A3)"
        elif statics[k]:
            row["why"] = "still picture: a ramp would not show"
        elif lengths[k] < cfg["min_slot_sec"]:
            row["why"] = f"slot {lengths[k]} s < {cfg['min_slot_sec']} s"
        elif k in avoid:
            row["why"] = "the slot's punch-in sits on its measured action peak (a ramp would move it)"
        elif len(out) >= cfg["max_per_video"]:
            row["why"] = f"budget: {cfg['max_per_video']} per video"
        else:
            row.update({"accent": {"t": hit[0], "kind": hit[1]} if on_accent else None, "ramp": True})
            out[k] = row
        trace.append(row)
    return out, sorted(trace, key=lambda r: r["into"])


def apply_ramp(o: SlotOut, length: float, room: float, target: dict, cfg: dict) -> dict:
    """Ramp the slot's last ramp_sec into the cut (effects.ramp_pieces) when it is not already retimed and its
    clip has the source for it (rule 2); returns the edit-report row."""
    row = {"tool": "speed_ramp", "params": {"ramp_sec": cfg["ramp_sec"], "steps": cfg["steps"]},
           "source": "edit_tools speed_ramp", "notes": [], "into_slot": target["into"], "cut": target["cut"],
           "accent": target["accent"]}
    if o.core:
        row["dropped"] = True
        row["notes"].append("the slot is already retimed by another tool")
        return row
    tried = []
    cut_pieces = head_ramp_pieces if cfg.get("position") == "head" else ramp_pieces
    for rs in cfg.get("ramp_sec_options") or [cfg["ramp_sec"]]:  # a shorter ramp before giving up
        pieces, used = cut_pieces(length, min(rs, length), cfg["steps"])
        if used <= room + 1e-6:
            break
        tried.append(f"{rs} s needs {used:.2f} s")
    else:
        row["dropped"] = True
        row["notes"].append(f"needs more source than the clip has ({room:.2f} s; {'; '.join(tried)}) (rule 2)")
        return row
    if tried:
        row["notes"].append(f"shortened ramp: {'; '.join(tried)} of {room:.2f} s, {rs} s fits (§34.1)")
        row["params"] = {**row["params"], "ramp_sec": rs}
    o.core, o.consumed = pieces, used
    row["source_used_sec"] = round(used, 3)
    return row


def zoom_plan(o: SlotOut, pre: float, length: float, focus: tuple[float, float]) -> ZoomPlan | None:
    """Local-time zoom of the slot (the picture input starts `pre` seconds before the slot)."""
    z = ZoomPlan(fx=focus[0], fy=focus[1])
    if o.kb:
        z.kb_zoom, z.kb_dir, z.kb_pan = o.kb["zoom"], o.kb["direction"], o.kb["pan"]
        z.kb_t0, z.kb_t1 = 0.0, pre + length
        if o.kb["pan"] != "none":
            z.fx = z.fy = 0.5
    z.punches = [(pre + m, zoom, ramp) for m, zoom, ramp in o.punches]
    z.pulses = [(pre + a, pre + b, zoom, 0.12) for a, b, zoom in o.holds]
    return z if z.active else None


def boundary_kind(t: Treatment | None, rc: dict | None = None) -> tuple[str, float] | None:
    """(xfade transition or 'cut', length) of an edit-tool transition; None = the style rule decides. A flash is a
    cut with an exposure flash on the incoming shot (boundary_flashes)."""
    if t is None:
        return None
    if t.tool == "cut":
        return "cut", 0.0
    x = xfade_name(t.tool, t.params, rc)
    return (x or "cut"), (t.params.get("sec", 0.0) if x else 0.0)


def boundary_windows(plan: EditPlan, times: list[float], used: list[tuple[str, float]],
                     rc: dict | None = None) -> list[Window]:
    """Motion blur over the fast middle of each whip that kept its transition (times = output boundary seconds)."""
    share = (rc or {}).get("whip_blur_share", 1.0)
    out = []
    for t, T, (kind, d) in zip(plan.boundaries, times, used, strict=True):
        if t is None:
            continue
        if t.tool == "whip" and kind != "cut":
            ax = "whip_h" if t.params["direction"] in ("left", "right") else "whip_v"
            out.append(Window(ax, round(T - d * share / 2, 3), round(T + d * share / 2, 3)))
    return out


def boundary_flashes(plan: EditPlan, times: list[float]) -> list[tuple[float, float, float]]:
    """(t, amount, sec) of each flash cut: the incoming shot starts lit and settles (output time)."""
    return [(round(T, 3), t.params["amount"], t.params["sec"]) for t, T in zip(plan.boundaries, times, strict=True)
            if t is not None and t.tool == "flash"]


def beat_pulses(beats: list[float], p: dict, until: float, rc: dict) -> list[tuple[float, float, float]]:
    every = int(p["every"])
    sel = [b for k, b in enumerate(sorted(beats)) if k % every == 0 and 0.2 < b < until - 0.1]
    return [(round(b, 3), p["zoom"], rc["pulse_sec"]) for b in sel[: rc["pulse_max"]]]


def video_filters(plan: EditPlan, looks: dict, W: int, H: int, hits: list[Hit], flashes: list[tuple],
                  pulses: list[tuple], windows: list[Window], rc: dict) -> list[str]:
    """Post-join filter chain: look → sharpen → pulses and shakes → transition effects → flashes → vignette."""
    out = []
    v = plan.video
    if "look" in v:
        out.append(look_chain(looks[v["look"].params["name"]], v["look"].params["intensity"]))
    if "sharpen" in v and v["sharpen"].params["amount"] > 0:
        out.append(f"unsharp=5:5:{v['sharpen'].params['amount']}:5:5:0")
    m = motion_chain(W, H, pulses, hits, rc)
    if m:
        out.append(m)
    w = window_chain(windows, W, H, rc)
    if w:
        out.append(w)
    f = flash_chain(hits, flashes, rc["flash_max"], rc["flash_sec"], rc.get("flash_style", "white"),
                    rc.get("flash_gamma_per_amount", 2.0))
    if f:
        out.append(f)
    if "vignette" in v:
        out.append(f"vignette=angle={v['vignette'].params['strength'] * rc['vignette_max_angle']:.3f}")
    return out
