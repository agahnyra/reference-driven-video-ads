"""Edit effects as FFmpeg filter strings (pure builders; spec: F3x design §17).

Slot effects work in the segment's local time (t = 0 at the start of its picture input, the video handle included):
speed pieces (speed up, slow motion, freeze), and one zoom expression (Ken Burns, punch-in, freeze zoom) about a
focus point that code measured. Video effects work on the joined output timeline: colour look, sharpening, vignette,
beat pulses, impact shake and flash, whip blur and glitch around transitions, and the progress bar. Times and
positions are always computed by code; the model only chose the tools (edit_tools.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

XFADE_OF = {  # boundary tool → ffmpeg xfade transition (None: a cut, effects only; custom: built below)
    "dissolve": "fade", "dip_black": "fadeblack", "flash": None,
    "zoom": "custom:zoom_through", "whip": "custom:whip",
}
CUSTOM = "custom:"


def _smoother(v: str) -> str:
    """Smootherstep 6v⁵ − 15v⁴ + 10v³: zero speed and acceleration at both ends (an eased, filmic move)."""
    return f"{v}*{v}*{v}*({v}*(6*{v}-15)+10)"


# Custom xfade expressions are written out in full, with no st()/ld() registers: xfade runs the expression in slice
# threads that share one register file, so stored values race and tear the picture (ffmpeg 5.1).
PW, PH = "W", "H"  # xfade takes no subsampled formats (ffmpeg converts to 4:4:4): every plane is W x H
EASE = _smoother("(1-P)")  # xfade's P runs 1 → 0; 1 − P is the progress


def _sample(src: str, x: str, y: str) -> str:
    """Pixel of input a or b at (x, y) on the plane being processed (xfade custom expression), clamped inside it."""
    x, y = f"clip({x},0,{PW}-1)", f"clip({y},0,{PH}-1)"
    return f"if(eq(PLANE,0),{src}0({x},{y}),if(eq(PLANE,1),{src}1({x},{y}),{src}2({x},{y})))"


def whip_expr(direction: str) -> str:
    """Eased push: both shots travel together (smootherstep over the transition), no linear slide, no seam that
    stops."""
    if direction in ("left", "right"):
        sx = f"(X+{EASE}*{PW})" if direction == "left" else f"(X-{EASE}*{PW})"
        inside = f"lt({sx},{PW})" if direction == "left" else f"gte({sx},0)"
        other = f"{sx}-{PW}" if direction == "left" else f"{sx}+{PW}"
        return f"if({inside},{_sample('a', sx, 'Y')},{_sample('b', other, 'Y')})"
    sy = f"(Y+{EASE}*{PH})" if direction == "up" else f"(Y-{EASE}*{PH})"
    inside = f"lt({sy},{PH})" if direction == "up" else f"gte({sy},0)"
    other = f"{sy}-{PH}" if direction == "up" else f"{sy}+{PH}"
    return f"if({inside},{_sample('a', 'X', sy)},{_sample('b', 'X', other)})"


def zoom_through_expr(zoom_out: float, zoom_in: float, mix_start: float, mix_len: float) -> str:
    """Eased zoom through the cut: the outgoing shot pushes in by zoom_out, the incoming shot settles from
    1 + zoom_in to 1, and the picture mixes over [mix_start, mix_start + mix_len] of the progress (no flat-colour
    frame, unlike xfade zoomin)."""
    za, zb = f"(1+{zoom_out:.4f}*{EASE})", f"(1+{zoom_in:.4f}*(1-{EASE}))"
    mix = _smoother(f"clip(((1-P)-{mix_start:.3f})/{mix_len:.3f},0,1)")

    def at(src: str, z: str) -> str:
        return _sample(src, f"{PW}/2+(X-{PW}/2)/{z}", f"{PH}/2+(Y-{PH}/2)/{z}")
    return f"{at('a', za)}*(1-{mix})+{at('b', zb)}*{mix}"


def xfade_name(tool: str, params: dict, rc: dict | None = None) -> str | None:
    """ffmpeg xfade transition of a boundary tool: a built-in name, `custom:<expression>`, or None (a cut).
    rc = edit_tools render settings (zoom_through values)."""
    x = XFADE_OF.get(tool, tool)
    if x == "custom:whip":
        return CUSTOM + whip_expr(params.get("direction", "left"))
    if x == "custom:zoom_through":
        z = (rc or {})["zoom_through"]
        return CUSTOM + zoom_through_expr(z["zoom_out"], z["zoom_in"], z["mix_start"], z["mix_len"])
    return x


def xfade_arg(kind: str) -> str:
    """`transition=` argument of an xfade join (ffmpeg.py)."""
    return f"custom:expr='{kind[len(CUSTOM):]}'" if kind.startswith(CUSTOM) else kind


@dataclass
class Piece:
    """Part of a slot's source in local seconds [a, b) played at `factor` (0 = hold the frame at a for `hold` s)."""
    a: float
    b: float
    factor: float = 1.0
    hold: float = 0.0

    @property
    def out_len(self) -> float:
        return self.hold if self.factor == 0 else (self.b - self.a) / self.factor


def merge_pieces(pieces: list[Piece]) -> list[Piece]:
    out: list[Piece] = []
    for p in pieces:
        if p.factor != 0 and p.b - p.a <= 1e-4:
            continue
        if out and p.factor == 1.0 and out[-1].factor == 1.0 and abs(out[-1].b - p.a) < 1e-6:
            out[-1] = Piece(out[-1].a, p.b)
        else:
            out.append(p)
    return out


def speed_pieces(core_len: float, factor: float) -> tuple[list[Piece], float]:
    """Constant speed over the slot: output length core_len uses core_len × factor of source."""
    used = core_len * factor
    return [Piece(0.0, used, factor)], used


def ramp_pieces(core_len: float, ramp_sec: float, steps: list[float]) -> tuple[list[Piece], float]:
    """Speed ramp into the slot's end: normal speed, then the last ramp_sec output seconds in equal steps
    at the listed factors (rising); the slot keeps its output length and uses more source."""
    lead = max(0.0, core_len - ramp_sec)
    part = (core_len - lead) / len(steps)
    pieces, a = [Piece(0.0, lead)], lead
    for f in steps:
        b = round(a + part * f, 4)
        pieces.append(Piece(a, b, f))
        a = b
    return pieces, a


def head_ramp_pieces(core_len: float, ramp_sec: float, steps: list[float]) -> tuple[list[Piece], float]:
    """Speed ramp out of the slot's start (e.g. x1.6 down to x1.0 over the first 0.5 s): the first
    ramp_sec output seconds in equal steps at the listed factors, then normal speed; the slot keeps its output
    length and uses more source."""
    ramp = min(ramp_sec, core_len)
    part = ramp / len(steps)
    pieces, a = [], 0.0
    for f in steps:
        b = round(a + part * f, 4)
        pieces.append(Piece(a, b, f))
        a = b
    end = round(a + core_len - ramp, 4)
    pieces.append(Piece(a, end))
    return pieces, end


def slow_pieces(core_len: float, m: float, sec: float, factor: float) -> tuple[list[Piece], float]:
    """Normal → slow for `sec` output seconds from slot time m → normal; the slot keeps its output length."""
    slow_src = sec * factor
    used = core_len - sec + slow_src
    return [Piece(0.0, m), Piece(m, m + slow_src, factor), Piece(m + slow_src, used)], used


def freeze_pieces(core_len: float, m: float, sec: float) -> tuple[list[Piece], float]:
    """Normal → frame at m held for `sec` → normal; the slot keeps its output length."""
    used = core_len - sec
    return [Piece(0.0, m), Piece(m, m, 0.0, sec), Piece(m, used)], used


def with_handles(core: list[Piece], pre: float, post: float) -> list[Piece]:
    """Shift core pieces (slot time) behind the pre handle and add both handles at normal speed."""
    if not core:
        return []
    shifted = [Piece(p.a + pre, p.b + pre, p.factor, p.hold) for p in core]
    end = max(p.b for p in shifted)
    return merge_pieces([Piece(0.0, pre), *shifted, Piece(end, end + post)])


def atempo_chain(f: float) -> str:
    """atempo accepts 0.5–100 per instance: chain instances for slower factors."""
    parts = []
    while f < 0.5 - 1e-9:
        parts.append("atempo=0.5")
        f /= 0.5
    parts.append(f"atempo={f:.4f}")
    return ",".join(parts)


def video_pieces(src: str, dst: str, pieces: list[Piece], fps: int, tag: str) -> list[str]:
    """[src] → trimmed, retimed and held pieces → [dst] (constant frame rate)."""
    if not pieces or (len(pieces) == 1 and pieces[0].factor == 1.0):
        return [f"[{src}]null[{dst}]"]
    k = len(pieces)
    out = [f"[{src}]split={k}" + "".join(f"[{tag}s{j}]" for j in range(k))]
    for j, p in enumerate(pieces):
        if p.factor == 0:
            out.append(f"[{tag}s{j}]trim=start={p.a:.4f}:duration={1 / fps:.5f},setpts=PTS-STARTPTS,"
                       f"tpad=stop_mode=clone:stop_duration={p.hold:.4f}[{tag}p{j}]")
        else:
            out.append(f"[{tag}s{j}]trim=start={p.a:.4f}:end={p.b:.4f},setpts=(PTS-STARTPTS)/{p.factor:.4f}"
                       f"[{tag}p{j}]")
    out.append("".join(f"[{tag}p{j}]" for j in range(k)) + f"concat=n={k}:v=1:a=0,fps={fps}[{dst}]")
    return out


def audio_pieces(src: str, dst: str, pieces: list[Piece], sr: int, tag: str) -> list[str]:
    """Same retiming for the slot's own sound: atempo keeps the pitch; a held frame is silent."""
    if not pieces or (len(pieces) == 1 and pieces[0].factor == 1.0):
        return [f"[{src}]anull[{dst}]"]
    k = len(pieces)
    out = [f"[{src}]asplit={k}" + "".join(f"[{tag}s{j}]" for j in range(k))]
    for j, p in enumerate(pieces):
        if p.factor == 0:
            out.append(f"[{tag}s{j}]anullsink")
            out.append(f"anullsrc=r={sr}:cl=stereo,atrim=0:{p.hold:.4f}[{tag}p{j}]")
        else:
            tempo = "" if p.factor == 1.0 else "," + atempo_chain(p.factor)
            out.append(f"[{tag}s{j}]atrim=start={p.a:.4f}:end={p.b:.4f},asetpts=PTS-STARTPTS{tempo}[{tag}p{j}]")
    out.append("".join(f"[{tag}p{j}]" for j in range(k)) + f"concat=n={k}:v=0:a=1[{dst}]")
    return out


# ---------------------------------------------------------------- zoom (slot, local time)

@dataclass
class ZoomPlan:
    """Zoom over local time t: Ken Burns (linear over [t0, t1]) + punches (eased ramps) + holds (freeze zoom)."""
    kb_zoom: float = 0.0
    kb_dir: str = "in"
    kb_pan: str = "none"
    kb_t0: float = 0.0
    kb_t1: float = 1.0
    punches: list[tuple[float, float, float]] = field(default_factory=list)  # (t, zoom, ramp)
    pulses: list[tuple[float, float, float, float]] = field(default_factory=list)  # (a, b, zoom, ramp) up then down
    fx: float = 0.5  # focus point (share of the frame)
    fy: float = 0.5

    @property
    def active(self) -> bool:
        return self.kb_zoom > 0 or bool(self.punches) or bool(self.pulses)

    @property
    def precise(self) -> bool:
        """Slow moves need sub-pixel precision (computed at twice the size); fast punches do not."""
        return self.kb_zoom > 0 and not self.punches and not self.pulses


def _p(t0: float, r: float) -> str:
    return f"clip((t-{t0:.4f})/{max(r, 1e-3):.4f},0,1)"


def zoom_expr(z: ZoomPlan) -> str:
    terms = []
    if z.kb_zoom > 0:
        lin = f"clip((t-{z.kb_t0:.4f})/{max(z.kb_t1 - z.kb_t0, 0.1):.4f},0,1)"
        if z.kb_pan != "none":
            terms.append(f"{z.kb_zoom:.4f}")  # constant overscan, the pan moves across it
        elif z.kb_dir == "out":
            terms.append(f"{z.kb_zoom:.4f}*(1-{lin})")
        else:
            terms.append(f"{z.kb_zoom:.4f}*{lin}")
    for t, zoom, ramp in z.punches:
        terms.append(f"{zoom:.4f}*(1-pow(1-{_p(t, ramp)},2))")
    for a, b, zoom, ramp in z.pulses:
        terms.append(f"{zoom:.4f}*({_p(a, ramp)}-{_p(b, ramp)})")
    return "+".join(terms) or "0"


def pan_expr(z: ZoomPlan, axis: str) -> str:
    """Crop offset share (0..1 of the overscan) for x or y."""
    focus = z.fx if axis == "x" else z.fy
    if z.kb_zoom > 0 and z.kb_pan != "none" and not z.punches:
        lin = f"clip((t-{z.kb_t0:.4f})/{max(z.kb_t1 - z.kb_t0, 0.1):.4f},0,1)"
        moves = {"left": ("x", f"(1-{lin})"), "right": ("x", lin), "up": ("y", f"(1-{lin})"), "down": ("y", lin)}
        ax, e = moves[z.kb_pan]
        if ax == axis:
            return e
        return "0.5"
    return f"{min(max(focus, 0.0), 1.0):.4f}"


def zoom_chain(w: int, h: int, z: ZoomPlan) -> str:
    """',scale…,crop…' appended to a stream already at w×h; nothing when no zoom is planned."""
    if not z.active:
        return ""
    k = 2 if z.precise else 1
    e = zoom_expr(z)
    tail = f",scale={w}:{h}:flags=area" if k == 2 else ""
    return (f",scale=w='{k * w}*(1+{e})':h=-2:eval=frame:flags=bicubic,"
            f"crop={k * w}:{k * h}:x='{pan_expr(z, 'x')}*(iw-ow)':y='{pan_expr(z, 'y')}*(ih-oh)'{tail}")


# ---------------------------------------------------------------- video effects (output timeline)

def look_chain(look: dict, intensity: float) -> str:
    """Parametric colour look scaled toward neutral by intensity: eq + vibrance + colorbalance."""
    k = min(max(intensity, 0.0), 1.0)

    def lerp(v: float, neutral: float) -> float:
        return round(neutral + (v - neutral) * k, 4)

    sh, hi = look.get("shadows", [0, 0, 0]), look.get("highlights", [0, 0, 0])
    f = (f"eq=contrast={lerp(look['contrast'], 1)}:saturation={lerp(look['saturation'], 1)}:"
         f"gamma={lerp(look['gamma'], 1)}:brightness={lerp(look['brightness'], 0)}")
    if look.get("vibrance"):
        f += f",vibrance=intensity={lerp(look['vibrance'], 0)}"
    if any(sh) or any(hi):
        f += (f",colorbalance=rs={lerp(sh[0], 0)}:gs={lerp(sh[1], 0)}:bs={lerp(sh[2], 0)}:"
              f"rh={lerp(hi[0], 0)}:gh={lerp(hi[1], 0)}:bh={lerp(hi[2], 0)}")
    return f


@dataclass
class Hit:
    """An impact on the output timeline: shake (share of the short side) and flash (added brightness)."""
    t: float
    shake: float
    flash: float
    sec: float


@dataclass
class Window:
    kind: str  # whip_h | whip_v | glitch
    a: float
    b: float


def motion_chain(W: int, H: int, pulses: list[tuple[float, float, float]], hits: list[Hit], rc: dict) -> str:
    """Beat pulses (zoom bumps) and impact shakes on the joined video, in one per-frame scale + crop."""
    shakes = [h for h in hits if h.shake > 0]
    if not pulses and not shakes:
        return ""
    over = 2 * max((h.shake for h in shakes), default=0.0)  # overscan so the shake never shows an edge
    zt = [f"{z:.4f}*exp(-pow((t-{t:.3f})/{max(w, 0.02) / 2:.3f},2))" for t, z, w in pulses]
    z = "+".join([f"{over:.4f}", *zt])
    unit = min(W, H)
    sx, sy = [], []
    for h in shakes:
        env = f"between(t,{h.t:.3f},{h.t + h.sec:.3f})*exp(-{rc['shake_decay']}*(t-{h.t:.3f}))"
        amp = h.shake * unit
        sx.append(f"{amp:.2f}*{env}*sin({2 * math.pi * rc['shake_hz']:.3f}*(t-{h.t:.3f}))")
        sy.append(f"{amp * 0.7:.2f}*{env}*cos({2 * math.pi * rc['shake_hz'] * 0.8:.3f}*(t-{h.t:.3f}))")
    x = "(iw-ow)/2" + "".join(f"+{s}" for s in sx)
    y = "(ih-oh)/2" + "".join(f"+{s}" for s in sy)
    return (f"scale=w='{W}*(1+{z})':h=-2:eval=frame:flags=bicubic,"
            f"crop={W}:{H}:x='clip({x},0,iw-ow)':y='clip({y},0,ih-oh)'")


def flash_list(hits: list[Hit], extra: list[tuple[float, float, float]],
                hit_sec: float | None = None) -> list[tuple[float, float, float]]:
    """(t, amount, sec) of every flash: impacts (lasting hit_sec, their shake may last longer) and the extra ones."""
    return ([(h.t, h.flash, min(h.sec, hit_sec or h.sec)) for h in hits if h.flash > 0]
            + [e for e in extra if e[1] > 0])


def flash_chain(hits: list[Hit], extra: list[tuple[float, float, float]], cap: float = 1.0,
                hit_sec: float | None = None, style: str = "white", gamma_per_amount: float = 2.0) -> str:
    """Exposure flashes that ramp down over each flash.

    Overlapping flashes (a freeze and an impact on the same moment) take the larger amount A, not the sum, and A
    never exceeds `cap`. extra: (t, amount, sec).
    style "white": a mix toward white, v' = v(1-A) + A (eq: contrast 1-A, brightness A/2, saturation 1-A). Detail
    keeps only (1-A) of its contrast, so a strong or frequent flash reads as a grey veil.
    style "gamma": a gamma pop, gamma = 1 + gamma_per_amount × A. Mid-tones light up while black stays black and
    white stays white, so the frame keeps its full contrast (used for the end-card reward pop)."""
    fl = flash_list(hits, extra, hit_sec)
    if not fl:
        return ""
    terms = [f"{min(a, cap):.3f}*between(t,{t:.3f},{t + d:.3f})*(1-(t-{t:.3f})/{d:.3f})" for t, a, d in fl]
    a = terms[0]
    for term in terms[1:]:
        a = f"max({a},{term})"
    if style == "gamma":
        return f"eq=gamma='1+{gamma_per_amount:.3f}*({a})':eval=frame"
    return f"eq=contrast='1-({a})':brightness='({a})/2':saturation='1-({a})':eval=frame"


def pick_flashes(fl: list[tuple[float, float, float]], quiet: list[tuple[float, float]], max_count: int | None
                 ) -> tuple[list[tuple[float, float, float]], list[dict]]:
    """Flashes kept and dropped (with the reason, R8): none starts inside a quiet span (the hook and closing slots:
    the stop-the-scroll frame and the payoff stay clean), then at most max_count, the strongest first (a tie keeps
    the later one, the payoff). Pure."""
    kept, dropped = [], []
    for f in fl:
        span = next((q for q in quiet if q[0] - 1e-6 <= f[0] < q[1]), None)
        if span is not None:
            dropped.append({"t": f[0], "amount": f[1], "why": f"inside the quiet span {list(span)}"})
        else:
            kept.append(f)
    if max_count is not None and len(kept) > max_count:
        order = sorted(kept, key=lambda f: (f[1], f[0]), reverse=True)
        keep = set(order[:max_count])
        dropped += [{"t": f[0], "amount": f[1], "why": f"over flash_max_count {max_count}"} for f in kept
                    if f not in keep]
        kept = [f for f in kept if f in keep]
    return kept, dropped


def window_chain(wins: list[Window], W: int, H: int, rc: dict) -> str:
    """Directional blur around whip transitions (the fast middle of the eased push); chroma split and noise around
    glitch cuts (glitch is retired, kept for old reports)."""
    out = []
    unit = min(W, H)
    for w in wins:
        en = f"enable='between(t,{w.a:.3f},{w.b:.3f})'"
        if w.kind in ("whip_h", "whip_v"):
            ang = 0 if w.kind == "whip_h" else 90
            out.append(f"dblur=angle={ang}:radius={max(1, int(rc['whip_blur_px_share'] * unit))}:{en}")
        elif w.kind == "glitch":
            s = max(2, int(rc["glitch_shift_share"] * unit))
            out.append(f"chromashift=cbh={s}:crh=-{s}:cbv={s // 2}:{en}")
            out.append(f"noise=alls={rc['glitch_noise']}:allf=t:{en}")
    return ",".join(out)


@dataclass(frozen=True)
class BarBox:
    """Canvas box of the progress bar (px) and the rule that placed it (R8)."""
    x: int
    y: int
    w: int
    h: int
    anchor: str  # canvas_edge | safe_edge
    position: str  # top | bottom

    def as_list(self) -> list[int]:
        return [self.x, self.y, self.w, self.h]


def progress_bar_box(W: int, H: int, aspect_ratio: str, position: str, safe: dict, pcfg: dict) -> BarBox:
    """Where the progress bar goes (edit_tools.json progress_bar_layout).

    `canvas_edge` (the default for every format): full width, flush with the top or bottom edge of the canvas.
    `safe_edge` (an older rule, kept for an explicit anchor): inset to the side safe margins, on the inner side of
    the top or bottom safe line. The layout's `position`, when set, overrides the progress_bar tool's position."""
    position = pcfg.get("position") or position
    h = max(4, int(round(pcfg["height_share"] * min(W, H) / 2)) * 2)
    anchor = pcfg["anchor"].get(aspect_ratio, pcfg["anchor"]["default"])
    if anchor == "canvas_edge":
        x, w, y = 0, W, (0 if position == "top" else H - h)
    else:
        x = int(round(safe["side"] * W))
        w = W - 2 * x
        y = int(round(safe["top"] * H)) if position == "top" else int(round((1 - safe["bottom"]) * H)) - h
    return BarBox(x, y, w, h, anchor, position)


def content_safe(safe: dict, box: BarBox | None, H: int, gap_share: float) -> dict:
    """The safe zone for text, callout labels and subtitles: the channel safe zone, shrunk on the bar's side so
    nothing sits on or against the bar (gap_share of H between them)."""
    out = dict(safe)
    if box is None:
        return out
    if box.position == "top":
        out["top"] = max(safe["top"], (box.y + box.h) / H + gap_share)
    else:
        out["bottom"] = max(safe["bottom"], (H - box.y) / H + gap_share)
    return out


def progress_bar_filter(box: BarBox, color_hex: str, pcfg: dict, until: float, fps: int) -> tuple[str, str, str]:
    """(fill source, overlay filter, track filter prefix). The track is a dark box over the bar (legible on light
    and dark footage); the fill is a box-sized window cropped from a fill-then-transparent strip, so it grows from
    the box's left edge to its right edge at `until` (end card start or the end) and never leaves the box. crop
    evaluates x per frame (drawbox sizes are fixed at init in FFmpeg 5.1)."""
    c, tc = color_hex.lstrip("#"), pcfg["track_color"].lstrip("#")
    u = f"{until:.3f}"
    src = (f"color=c=0x{c}@{pcfg['fill_alpha']}:s={box.w}x{box.h}:r={fps}:d={u},format=rgba,"
           f"pad={2 * box.w}:{box.h}:0:0:color=black@0,crop={box.w}:{box.h}:x='{box.w}*(1-min(t/{u},1))':y=0")
    track = (f"drawbox=x={box.x}:y={box.y}:w={box.w}:h={box.h}:color=0x{tc}@{pcfg['track_alpha']}:t=fill:"
             f"enable='lt(t,{u})',")
    ov = f"overlay=x={box.x}:y={box.y}:eof_action=pass"
    return src, ov, track
