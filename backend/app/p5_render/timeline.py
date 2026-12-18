"""Cut and transition timeline (pure): boundary types between slots and the source handles they need
(spec: F3x design §5).

Output time T_k is the planned boundary (sum of slot lengths), so the total length equals the plan. A video
transition of length d between slot i and i+1 shows slot i until T_k + post_i and slot i+1 from T_k − pre_{i+1}
(post_i + pre_{i+1} = d). Video handles stay inside the analysed clip (T3.5 editing rule 2); if they do not fit,
the boundary falls back to a cut. Audio crossfades sit at T_k − j (J-cut lead j) and take their handles from the
media file, so no silence gap is left at a cut.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class SegTime:
    in_point: float
    out_point: float
    clip_start: float
    clip_end: float
    media_dur: float
    pre: float = 0.0  # video handle before in_point
    post: float = 0.0  # video handle after out_point
    a_pre: float = 0.0  # audio handle before in_point
    a_post: float = 0.0  # audio handle after out_point (negative: audio ends before the picture)

    @property
    def length(self) -> float:
        return round(self.out_point - self.in_point, 3)

    @property
    def v_in(self) -> float:
        return round(self.in_point - self.pre, 3)

    @property
    def v_len(self) -> float:
        return round(self.length + self.pre + self.post, 3)

    @property
    def a_in(self) -> float:
        return round(self.in_point - self.a_pre, 3)

    @property
    def a_len(self) -> float:
        return round(self.length + self.a_pre + self.a_post, 3)


@dataclass
class Boundary:
    kind: str  # "cut" or an xfade transition name ("dissolve" → fade)
    d: float  # video transition length
    audio_d: float
    j: float  # audio lead of the incoming slot
    reason: str = ""
    notes: list[str] = field(default_factory=list)
    vocabulary: dict = field(default_factory=dict)  # match score, whip direction, split edit (R8)

    def as_dict(self) -> dict:
        return asdict(self)


def boundary_categories(meta: list[dict], tcfg: dict, same_setting) -> list[tuple[str, str]]:
    """Category and reason of each of the len(meta)-1 boundaries: after_hook | scene_change | same_scene.
    meta: {role, setting, luma}."""
    out = []
    for i, (a, b) in enumerate(zip(meta, meta[1:], strict=False)):
        if i == 0 and a.get("role") == "hook":
            out.append(("after_hook", "after the hook (keep the energy)"))
            continue
        jump = abs((a.get("luma") or 0) - (b.get("luma") or 0))
        if not same_setting(a.get("setting"), b.get("setting")):
            out.append(("scene_change", f"setting changes ({a.get('setting')} → {b.get('setting')})"))
        elif jump >= tcfg["scene_luma_jump"]:
            out.append(("scene_change", f"luma jump {jump:.2f} ≥ {tcfg['scene_luma_jump']}"))
        else:
            out.append(("same_scene", "same scene"))
    return out


def boundary_kinds(meta: list[dict], tcfg: dict, same_setting) -> list[tuple[str, str]]:
    """Kind and reason of each of the len(meta)-1 boundaries from the style transition rule."""
    return [(tcfg[c], r) for c, r in boundary_categories(meta, tcfg, same_setting)]


def plan_handles(segs: list[SegTime], kinds: list[tuple], tcfg: dict,
                 splits: list[float] | None = None) -> list[Boundary]:
    """Fill the handles of segs in place and return the boundaries actually used. A kind entry is (kind, reason) or
    (kind, reason, length): an edit-tool transition brings its own length. `splits`: signed audio lead per
    boundary (split edits: + J, − L); None = the style J-cut on transitions only."""
    out: list[Boundary] = []
    for i, entry in enumerate(kinds):
        kind, reason = entry[0], entry[1]
        a, b = segs[i], segs[i + 1]
        d = (float(entry[2]) if len(entry) > 2 else float(tcfg["scene_change_sec"])) if kind != "cut" else 0.0
        notes: list[str] = []
        if d > 0:
            avail_o = max(0.0, a.clip_end - a.out_point)
            avail_i = max(0.0, b.in_point - b.clip_start)
            post = min(d / 2, avail_o)
            pre = d - post
            if pre > avail_i:
                pre = avail_i
                post = d - pre
            if post > avail_o + 1e-9 or pre < -1e-9:
                notes.append(f"no {d:.2f} s handle inside the clips (rule 2): cut instead")
                kind, d, pre, post = "cut", 0.0, 0.0, 0.0
            a.post, b.pre = round(post, 3), round(pre, 3)
        # audio: crossfade da centred at T - j, handles from the media file
        da = max(float(tcfg["audio_xfade_sec"]), d)
        j = splits[i] if splits is not None else (float(tcfg["j_cut_sec"]) if kind != "cut" else 0.0)
        for _ in range(3):
            a_post, b_pre = da / 2 - j, da / 2 + j
            if a.out_point + a_post <= a.media_dur + 1e-6 and b.in_point - b_pre >= -1e-6:
                break
            if j != 0:
                notes.append(f"{'J' if j > 0 else 'L'}-cut dropped: no audio handle")
                j = 0.0
            else:
                notes.append("audio crossfade shortened: no audio handle")
                da = max(0.0, min(2 * (a.media_dur - a.out_point), 2 * b.in_point, da))
        a.a_post, b.a_pre = round(da / 2 - j, 3), round(da / 2 + j, 3)
        out.append(Boundary(kind=kind, d=round(d, 3), audio_d=round(da, 3), j=round(j, 3), reason=reason,
                            notes=notes))
    return out


def shift_dark_lead(seg: SegTime, dark_sec: float) -> float:
    """Move the window past a dark lead-in, inside the clip (rule 2). Returns the shift applied."""
    room = max(0.0, seg.clip_end - seg.out_point)
    shift = round(min(dark_sec, room), 3)
    if shift > 0:
        seg.in_point = round(seg.in_point + shift, 3)
        seg.out_point = round(seg.out_point + shift, 3)
    return shift
