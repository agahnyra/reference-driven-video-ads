"""DFD 5.0: FFmpeg filter graph of the render (pure command builder + measuring helpers).

Each slot is cut from the original media (input seek, frame-accurate because it is re-encoded) with the handles
its transitions need, framed by the content-aware window (full bleed, or a fixed foreground over a blurred copy of
the frame), colour-matched, and optionally pushed in when the shot is static. Slots are joined with cuts (concat)
or short transitions (xfade); the audio of every slot carries its own handles and is joined with crossfades
(acrossfade, J-cut lead at scene changes). Text, CTA and the end card are image sequences drawn frame by frame
by textstyle.py / endcard.py (ffconcat lists); FFmpeg only places them. The end card blurs, freezes or keeps the
closing picture and fades a background still in under its content. Audio is the clips' original sound or a
user-supplied licensed track, loudness-normalised to the AUDIO_PLAN target (spec: F3x design §3–§7).
"""
from __future__ import annotations

import json
import re
import subprocess
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

from app.p5_render.anim import SeqLayer
from app.p5_render.effects import Piece, ZoomPlan, audio_pieces, video_pieces, xfade_arg, zoom_chain

XFADE = {"dissolve": "fade"}  # style name → ffmpeg xfade transition


@dataclass
class Segment:
    src: Path
    v_in: float  # source seek of the picture (in point minus handle)
    v_len: float  # picture length with handles
    a_in: float  # source seek of the sound
    a_len: float
    length: float  # planned slot length on the output timeline
    has_audio: bool
    crop: tuple[int, int, int, int]  # x, y, w, h of the window in source pixels
    grade: dict = field(default_factory=lambda: {"gamma": 1.0, "saturation": 1.0, "contrast": 1.0, "sharpen": 0.0})
    push_in: float = 0.0  # zoom added over the slot (static shots)
    bg_crop: tuple[int, int, int, int] | None = None  # stacked layout: background window
    pieces: list[Piece] = field(default_factory=list)  # speed/freeze pieces (local picture time, handles incl.)
    a_pieces: list[Piece] = field(default_factory=list)  # the same for the slot's own sound (local sound time)
    zoom: ZoomPlan | None = None  # Ken Burns / punch-in / freeze zoom (local output time)
    v_out: float | None = None  # picture length after retiming (None: v_len)
    a_out: float | None = None  # sound length after retiming (None: a_len)
    fg: tuple[int, int] | None = None  # framing: (top, height) of the picture over the blurred background
    crop_x: str | None = None  # pan: crop x as an expression of local time (None: static crop)
    overview_h: int | None = None  # split: whole frame on top (this height), the crop as a close-up below
    divider_px: int = 0
    divider_color: str = "0xFFFFFF"
    overview_top: int = 0  # split under a header lane: a blurred strip of the frame above the overview
    bg_gamma: float | str = 1.0  # backdrop floor: eq gamma (or its time expression), framing.backdrop
    restore: str = ""  # stabilise / denoise on the source frames (restore.source_chain), ends with ","

    speech: dict | None = None  # {"filter", "gain_db"} for the speaker's own sound

    @property
    def v_len_out(self) -> float:
        return self.v_out if self.v_out is not None else self.v_len

    @property
    def a_len_out(self) -> float:
        return self.a_out if self.a_out is not None else self.a_len


@dataclass
class Join:
    kind: str  # "cut" or a transition name
    d: float  # video transition length
    audio_d: float  # audio crossfade length


@dataclass
class EndCard:
    start: float
    sec: float
    content: SeqLayer  # components, animated
    mode: str = "blur"  # blur | freeze | keep: what happens to the closing picture
    blur_sigma: float = 30.0
    darken: float = 1.0
    fade_sec: float = 0.3
    bg_png: Path | None = None  # background still (gradients, solid, glow, brand image), fades in
    reward: dict | None = None  # PQ-10 (mode reward): zoom_in_sec, drift, blur_share, flash_sec
    reward_zoom: float = 1.0  # zoom at which the frozen frame's picture area fills the canvas
    reward_center: tuple[float, float] = (0.5, 0.5)  # crop centre of the zoom (share of the canvas)


@dataclass
class RenderJob:
    segments: list[Segment]
    out: Path
    workdir: Path
    cfg: dict  # render.json values: output, loudness, ...
    joins: list[Join] = field(default_factory=list)  # len(segments) - 1
    layout: str = "full_bleed"
    fg: tuple[int, int] | None = None  # stacked: (top y, height) of the foreground on the canvas
    pillar: tuple[int, int] | None = None  # pillar: (left x, width) of the full-height foreground
    bg_blur_sigma: float = 30.0
    bg_darken: float = 0.5
    bg_look: str = ""  # backdrop: extra filters on the blurred background (",eq=…")
    band_scrim: float = 0.0  # backdrop: darkening of the band above each slot's foreground
    texts: list[SeqLayer] = field(default_factory=list)
    end_card: EndCard | None = None
    audio_track: Path | None = None  # user audio (AUDIO_PLAN.source_audio); None = original clip sound
    subtitles: Path | None = None  # burned-in subtitles (.ass/.srt)
    post_filters: list[str] = field(default_factory=list)  # video effects on the joined timeline (look, hits)
    overlays: list[SeqLayer] = field(default_factory=list)  # callouts / freeze highlights (under the text)
    progress_bar: tuple[str, str, str] | None = None  # progress bar: (fill source, overlay filter, track prefix)
    fonts_dir: Path | None = None
    safe_bottom: float = 0.0  # channel bottom safe zone share (subtitles stay above it)
    extra_audio: list[tuple[Path, float, float, float]] = field(default_factory=list)  # (file, start, end, dB)
    duck_db: float | None = None  # original sound level under voiceover
    duck_expr: str | None = None  # original-sound gain envelope under the voice (ffmpeg volume expr, linear)
    speech_spans: list[tuple[float, float]] = field(default_factory=list)  # speaker slots (output s),
    # where the clip sound is neither lowered under the music nor ducked (it is levelled on the segment instead)
    original_db: float = 0.0  # original sound level (lowered under a music bed)
    end_fade_sec: float = 0.3
    frame_png: Path | None = None  # PQ-9: designed bands and picture frame (still), until frame_until
    frame_until: float = 0.0

    @property
    def two_pass(self) -> bool:
        return self.cfg["loudness"].get("mode") == "two_pass"

    @property
    def mix_path(self) -> Path:
        """Render target: the final file, or (two-pass loudness) an intermediate with uncompressed audio."""
        return self.workdir / "mix.mkv" if self.two_pass else self.out

    @property
    def total(self) -> float:
        return round(sum(s.length for s in self.segments), 3)


def wrap(text: str, width: int) -> str:
    """Wrap at most `width` characters per line with balanced lines: the narrowest width that needs no more lines
    than greedy wrapping (avoids an orphan word on the last line). A hyphenated compound (hex-grid) is one word: a
    line never breaks at its hyphen."""
    lines = textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False)
    if len(lines) <= 1:
        return "\n".join(lines) or text
    for w in range(max(len(x) for x in text.split()), width + 1):
        cand = textwrap.wrap(text, width=w, break_long_words=False, break_on_hyphens=False)
        if len(cand) <= len(lines):
            return "\n".join(cand)
    return "\n".join(lines)  # pragma: no cover


def _ff_path(p: Path) -> str:
    """Path quoted for a filter argument."""
    return str(p).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def grade_chain(g: dict, sharpen: bool = True) -> str:
    f = ""
    wb = g.get("wb")
    if wb:  # white balance toward the plan's median cast, before the tone and saturation match
        r, gg, b = wb["gains"]
        f = f"colorchannelmixer=rr={r}:gg={gg}:bb={b},"
    if isinstance(g["gamma"], str):  # exposure bridge: gamma over the segment's local time
        f += f"eq=gamma='{g['gamma']}':saturation={g['saturation']}:contrast={g['contrast']}:eval=frame"
    else:
        f += f"eq=gamma={g['gamma']}:saturation={g['saturation']}:contrast={g['contrast']}"
    if sharpen and g.get("sharpen"):
        f += f",unsharp=5:5:{g['sharpen']}:5:5:0"
    if sharpen and g.get("cas"):  # measured extra sharpening of a soft clip (restore.recovery_plan)
        f += f",cas=strength={g['cas']}"
    return f


def push_chain(w: int, h: int, zoom: float, dur: float) -> str:
    """Slow centred push-in over the slot, computed at twice the size so the per-frame rounding stays sub-pixel."""
    if zoom <= 0:
        return ""
    return (f",scale=w='{2 * w}*(1+{zoom}*t/{max(dur, 0.1):.3f})':h=-2:eval=frame:flags=bicubic,"
            f"crop={2 * w}:{2 * h}:(iw-ow)/2:(ih-oh)/2,scale={w}:{h}:flags=area")


def blur_chain(w: int, h: int, sigma: float) -> str:
    """Cheap strong blur: downscale ×8, Gaussian blur, upscale."""
    return (f"scale={max(2, w // 8)}:{max(2, h // 8)}:flags=area,gblur=sigma={max(0.5, sigma / 8):.2f},"
            f"scale={w}:{h}:flags=bicubic")


def _move(s: Segment, w: int, h: int) -> str:
    """Zoom of one slot: the edit plan's zoom, or the plain push-in on static shots."""
    if s.zoom is not None:
        return zoom_chain(w, h, s.zoom)
    return push_chain(w, h, s.push_in, s.v_len)


def segment_video(i: int, s: Segment, job: RenderJob) -> list[str]:
    o = job.cfg["output"]
    W, H, fps = o["width"], o["height"], o["fps"]
    x, y, w, h = s.crop
    out: list[str] = []
    if s.pieces:  # speed up, slow motion or freeze: retime first, the frame is cut from the result
        out += [f"[{i}:v]{s.restore}fps={fps},setpts=PTS-STARTPTS[raw{i}]"]
        out += video_pieces(f"raw{i}", f"rt{i}", s.pieces, fps, f"k{i}")
        base = f"[rt{i}]null"
    else:
        base = f"[{i}:v]{s.restore}fps={fps},setpts=PTS-STARTPTS"
    cx = f"'{s.crop_x}'" if s.crop_x else str(x)
    if s.overview_h:  # split: the whole frame on top, the window as a close-up below, a thin divider
        ot, ov = s.overview_top, s.overview_h
        dh = H - ot - ov
        div = (f",drawbox=x=0:y={max(0, ot + ov - s.divider_px // 2)}:w=iw:h={s.divider_px}:color={s.divider_color}"
               ":t=fill" if s.divider_px > 0 else "")
        if ot <= 0:
            return out + [
                f"{base},split=2[s{i}a][s{i}b]",
                f"[s{i}a]scale={W}:{ov}:flags=lanczos,{grade_chain(s.grade)}[ov{i}]",
                f"[s{i}b]crop={w}:{h}:{cx}:{y},scale={W}:{dh}:flags=lanczos{_move(s, W, dh)},"
                f"{grade_chain(s.grade)}[dt{i}]",
                f"[ov{i}][dt{i}]vstack=inputs=2{div},setsar=1,format=yuv420p,settb=AVTB[v{i}]",
            ]
        # header lane: the strip above the overview is the frame's blurred, darkened top (the bar's backdrop)
        return out + [
            f"{base},split=3[s{i}a][s{i}b][s{i}c]",
            f"[s{i}c]scale={W}:{ov}:flags=area,crop={W}:{min(ot, ov)}:0:0,scale={W}:{ot},"
            f"{blur_chain(W, ot, job.bg_blur_sigma)},lutyuv=y=val*{job.bg_darken}{job.bg_look},"
            f"{grade_chain(s.grade, sharpen=False)}"
            f"[hd{i}]",
            f"[s{i}a]scale={W}:{ov}:flags=lanczos,{grade_chain(s.grade)}[ov{i}]",
            f"[s{i}b]crop={w}:{h}:{cx}:{y},scale={W}:{dh}:flags=lanczos{_move(s, W, dh)},{grade_chain(s.grade)}[dt{i}]",
            f"[hd{i}][ov{i}][dt{i}]vstack=inputs=3{div},setsar=1,format=yuv420p,settb=AVTB[v{i}]",
        ]
    fgp = s.fg if s.fg is not None else (job.fg if job.layout == "stacked" else None)
    fx, fw = 0, W
    if fgp is None and job.layout == "pillar" and job.pillar is not None:
        fgp, (fx, fw) = (0, H), job.pillar
    if fgp is not None and s.bg_crop is not None:
        fy, fh = fgp
        bx, by, bw, bh = s.bg_crop
        scrim = (f",drawbox=x=0:y=0:w=iw:h={fy}:color=black@{job.band_scrim}:t=fill"
                 if job.band_scrim > 0 and fy > 0 else "")
        lift = (f",eq=gamma='{s.bg_gamma}':eval=frame" if isinstance(s.bg_gamma, str)
                else f",eq=gamma={s.bg_gamma}" if s.bg_gamma > 1.0 else "")
        return out + [
            f"{base},split=2[s{i}a][s{i}b]",
            f"[s{i}a]crop={bw}:{bh}:{bx}:{by},{blur_chain(W, H, job.bg_blur_sigma)},"
            f"lutyuv=y=val*{job.bg_darken}{lift}{job.bg_look}{scrim},{grade_chain(s.grade, sharpen=False)}[bg{i}]",
            f"[s{i}b]crop={w}:{h}:{cx}:{y},scale={fw}:{fh}:flags=lanczos{_move(s, fw, fh)},"
            f"{grade_chain(s.grade)}[fg{i}]",
            f"[bg{i}][fg{i}]overlay={fx}:{fy},setsar=1,format=yuv420p,settb=AVTB[v{i}]",
        ]
    return out + [f"{base},crop={w}:{h}:{cx}:{y},scale={W}:{H}:flags=lanczos{_move(s, W, H)},"
                  f"{grade_chain(s.grade)},setsar=1,format=yuv420p,settb=AVTB[v{i}]"]


def reward_chain(e: EndCard, W: int, H: int) -> str:
    """PQ-10: the frozen reward frame zooms in (ease-out, zoom_in_sec) until its picture area fills the canvas,
    then drifts slowly (× drift over the card); light blur, darkening and a gamma pop (+flash_peak) that decays over
    flash_sec (without flash_peak: a fade in from white)."""
    r = e.reward or {}
    z0, zi = max(1.0, e.reward_zoom), max(0.04, r.get("zoom_in_sec", 0.25))
    z1 = z0 * r.get("drift", 1.0)
    span = max(0.01, e.sec - zi)
    z = (f"if(lt(t,{zi:.3f}),1+{z0 - 1:.4f}*(1-pow(1-t/{zi:.3f},2)),"
         f"{z0:.4f}+{z1 - z0:.4f}*(t-{zi:.3f})/{span:.3f})")
    cx, cy = e.reward_center
    sig = r.get("blur_share", 0.0) * min(W, H)
    out = (f"scale=w='{2 * W}*{z}':h=-2:eval=frame:flags=bicubic,"
           f"crop={2 * W}:{2 * H}:'(iw-ow)*{cx:.4f}':'(ih-oh)*{cy:.4f}',scale={W}:{H}:flags=area")
    if sig > 0.3:
        out += f",gblur=sigma={sig:.2f}"
    if e.darken < 1:
        out += f",lutyuv=y=val*{e.darken}"
    if r.get("flash_sec", 0) > 0 and r.get("flash_peak") is not None:
        # a light gamma pop that decays over flash_sec and keeps black at black (a fade from full white, or an
        # additive brightness pop, reads as a washed grey frame)
        out += (f",eq=gamma='1+{r['flash_peak']:.3f}*pow(max(0,1-t/{r['flash_sec']:.3f}),2)':eval=frame")
    elif r.get("flash_sec", 0) > 0:
        out += f",fade=t=in:st=0:d={r['flash_sec']:.3f}:color=white"
    return out


def segment_audio(i: int, s: Segment, idx: int, sr: int) -> list[str]:
    """The slot's own sound with its handles; retimed like the picture when the slot has speed pieces."""
    head = (f"[{idx}:a]aformat=sample_rates={sr}:channel_layouts=stereo,asetpts=PTS-STARTPTS,"
            f"atrim=0:{s.a_len:.3f},apad=whole_dur={s.a_len:.3f}")
    sp = f",{s.speech['filter']},volume={s.speech['gain_db']}dB" if s.speech else ""  # speaker sound: cleaned, levelled
    if not s.a_pieces:
        return [f"{head}{sp}[a{i}]"]
    return [f"{head}[ar{i}]", *audio_pieces(f"ar{i}", f"at{i}", s.a_pieces, sr, f"u{i}"),
            f"[at{i}]atrim=0:{s.a_len_out:.3f},apad=whole_dur={s.a_len_out:.3f}{sp}[a{i}]"]


def spans_expr(spans: list[tuple[float, float]]) -> str:
    """1 inside any of the output-time spans, 0 outside (ffmpeg expression over t)."""
    return "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b in spans)


def gain_outside(spans: list[tuple[float, float]], db: float | None = None, expr: str | None = None) -> str:
    """volume filter: the level (dB) or envelope (linear expr) everywhere but inside the spans (gain 1 there)."""
    g = expr if expr is not None else f"{10 ** ((db or 0.0) / 20):.6f}"
    if not spans:
        return f"volume='{g}':eval=frame" if expr is not None else f"volume={db}dB"
    return f"volume='if(gt({spans_expr(spans)},0),1,{g})':eval=frame"


def build_command(job: RenderJob) -> list[str]:
    o, ld = job.cfg["output"], job.cfg["loudness"]
    W, H, fps, sr = o["width"], o["height"], o["fps"], o["sample_rate"]
    job.workdir.mkdir(parents=True, exist_ok=True)
    n = len(job.segments)
    if len(job.joins) != n - 1:
        job.joins = [Join("cut", 0.0, 0.0) for _ in range(n - 1)]
    args: list[str] = ["ffmpeg", "-y", "-v", "error"]
    for s in job.segments:  # inputs 0..n-1: pictures
        args += ["-ss", f"{s.v_in:.3f}", "-t", f"{s.v_len:.3f}", "-i", str(s.src)]
    nxt = n
    a_idx: dict[int, int] = {}
    if job.audio_track is None:
        for i, s in enumerate(job.segments):  # sound with its own handles
            if s.has_audio:
                a_idx[i] = nxt
                args += ["-ss", f"{max(0.0, s.a_in):.3f}", "-t", f"{s.a_len:.3f}", "-i", str(s.src)]
                nxt += 1
    o_idx = []
    for t in job.overlays:
        o_idx.append(nxt)
        args += ["-f", "concat", "-safe", "0", "-i", str(t.list_path)]
        nxt += 1
    t_idx = []
    for t in job.texts:
        t_idx.append(nxt)
        args += ["-f", "concat", "-safe", "0", "-i", str(t.list_path)]
        nxt += 1
    ec_idx = bg_idx = None
    if job.end_card is not None:
        ec_idx = nxt
        args += ["-f", "concat", "-safe", "0", "-i", str(job.end_card.content.list_path)]
        nxt += 1
        if job.end_card.bg_png is not None:
            bg_idx = nxt
            args += ["-loop", "1", "-framerate", str(fps), "-t", f"{job.end_card.sec:.3f}", "-i",
                     str(job.end_card.bg_png)]
            nxt += 1
    fr_idx = None
    if job.frame_png is not None and job.frame_until > 0:
        fr_idx = nxt
        # the still runs past frame_until and the overlay is switched off by time: every frame before the end-card
        # start has the frame (a still cut by its own frame count ends one frame early)
        args += ["-loop", "1", "-framerate", str(fps), "-t", f"{job.frame_until + 2 / fps:.3f}", "-i",
                 str(job.frame_png)]
        nxt += 1
    audio_idx = None
    if job.audio_track is not None:
        audio_idx = nxt
        args += ["-i", str(job.audio_track)]
        nxt += 1
    extra_idx = []
    for f, _, _, _ in job.extra_audio:
        extra_idx.append(nxt)
        args += ["-i", str(f)]
        nxt += 1

    fc: list[str] = []
    for i, s in enumerate(job.segments):
        fc += segment_video(i, s, job)
    # video joins: cuts → concat, transitions → xfade at (current length − d)
    cur, dur = "v0", job.segments[0].v_len_out
    for i in range(1, n):
        j, s = job.joins[i - 1], job.segments[i]
        if j.kind == "cut" or j.d <= 0:
            fc.append(f"[{cur}][v{i}]concat=n=2:v=1:a=0,settb=AVTB[c{i}]")
            dur += s.v_len_out
        else:
            fc.append(f"[{cur}][v{i}]xfade=transition={xfade_arg(XFADE.get(j.kind, j.kind))}:duration={j.d:.3f}:"
                      f"offset={dur - j.d:.3f}[c{i}]")
            dur += s.v_len_out - j.d
        cur = f"c{i}"
    total = job.total
    if job.post_filters:  # look, beat pulses, impacts, transition effects on the joined picture
        fc.append(f"[{cur}]" + ",".join(job.post_filters) + "[pf]")
        cur = "pf"
    if fr_idx is not None:  # the designed frame over the bands, after the picture's look, shake and flashes
        # (a steady frame: the shake overscan would otherwise move the bands into the picture, PQ-9)
        fc.append(f"[{fr_idx}:v]format=rgba,setpts=PTS-STARTPTS[frm]")
        fc.append(f"[{cur}][frm]overlay=0:0:eof_action=pass:enable='lt(t,{job.frame_until:.4f})'[fr]")
        cur = "fr"
    # end card: the closing picture is blurred (and darkened), frozen or kept; a background still fades in; the
    # animated components follow
    if job.end_card is not None:
        e = job.end_card
        if e.mode in ("blur", "freeze", "reward"):
            fc.append(f"[{cur}]split=2[em][ee]")
            if e.mode == "reward":
                fc.append(f"[ee]trim=start={e.start:.3f}:duration={1 / fps:.4f},setpts=PTS-STARTPTS,"
                          f"tpad=stop_mode=clone:stop_duration={e.sec:.3f},{reward_chain(e, W, H)},"
                          f"setpts=PTS+{e.start:.3f}/TB[eb]")
            elif e.mode == "blur":
                look = f"{blur_chain(W, H, e.blur_sigma)}" + (f",lutyuv=y=val*{e.darken}" if e.darken < 1 else "")
                fc.append(f"[ee]trim=start={e.start:.3f},setpts=PTS-STARTPTS,{look},format=yuva420p,"
                          f"fade=t=in:st=0:d={e.fade_sec:.3f}:alpha=1,setpts=PTS+{e.start:.3f}/TB[eb]")
            else:
                look = f",lutyuv=y=val*{e.darken}" if e.darken < 1 else ""
                fc.append(f"[ee]trim=start={e.start:.3f}:duration={1 / fps:.4f},setpts=PTS-STARTPTS,"
                          f"tpad=stop_mode=clone:stop_duration={e.sec:.3f}{look},setpts=PTS+{e.start:.3f}/TB[eb]")
            fc.append("[em][eb]overlay=0:0:eof_action=pass[ec0]")
            cur = "ec0"
        if bg_idx is not None:
            fc.append(f"[{bg_idx}:v]format=rgba,fade=t=in:st=0:d={e.fade_sec:.3f}:alpha=1,"
                      f"setpts=PTS+{e.start:.3f}/TB[ebg]")
            fc.append(f"[{cur}][ebg]overlay=0:0:eof_action=pass[ec1]")
            cur = "ec1"
        fc.append(f"[{ec_idx}:v]fps={fps},format=rgba,setpts=PTS-STARTPTS+{e.content.start:.3f}/TB[ecp]")
        fc.append(f"[{cur}][ecp]overlay=x={e.content.x}:y={e.content.y}:eof_action=pass[ec2]")
        cur = "ec2"
    for k, (t, idx) in enumerate(zip(job.overlays, o_idx, strict=True)):  # callouts under the text
        fc.append(f"[{idx}:v]fps={fps},format=rgba,setpts=PTS-STARTPTS+{t.start:.3f}/TB[o{k}]")
        fc.append(f"[{cur}][o{k}]overlay=x={t.x}:y={t.y}:eof_action=pass[ox{k}]")
        cur = f"ox{k}"
    for k, (t, idx) in enumerate(zip(job.texts, t_idx, strict=True)):
        fc.append(f"[{idx}:v]fps={fps},format=rgba,setpts=PTS-STARTPTS+{t.start:.3f}/TB[t{k}]")
        fc.append(f"[{cur}][t{k}]overlay=x={t.x}:y={t.y}:eof_action=pass[tx{k}]")
        cur = f"tx{k}"
    if job.progress_bar is not None:
        src, ov, track = job.progress_bar
        fc.append(f"{src}[pbs]")
        fc.append(f"[{cur}]{track}null[pbt]")
        fc.append(f"[pbt][pbs]{ov}[pb]")
        cur = "pb"
    if job.subtitles is not None:
        fdir = f":fontsdir='{_ff_path(job.fonts_dir)}'" if job.fonts_dir else ""
        fc.append(f"[{cur}]subtitles='{_ff_path(job.subtitles)}'{fdir}[vs]")
        cur = "vs"
    vlast = cur

    # sound
    if job.audio_track is None:
        for i, s in enumerate(job.segments):
            if i in a_idx:
                fc += segment_audio(i, s, a_idx[i], sr)
            else:
                fc.append(f"anullsrc=r={sr}:cl=stereo,atrim=0:{s.a_len_out:.3f}[a{i}]")
        acur = "a0"
        for i in range(1, n):
            j = job.joins[i - 1]
            if j.audio_d > 0:
                fc.append(f"[{acur}][a{i}]acrossfade=d={j.audio_d:.3f}:c1=qsin:c2=qsin[ax{i}]")
            else:
                fc.append(f"[{acur}][a{i}]concat=n=2:v=0:a=1[ax{i}]")
            acur = f"ax{i}"
        fc.append(f"[{acur}]atrim=0:{total:.3f},apad=whole_dur={total:.3f},"
                  f"{gain_outside(job.speech_spans, db=job.original_db)},"
                  f"afade=t=in:d=0.02,afade=t=out:st={max(0.0, total - job.end_fade_sec):.3f}:"
                  f"d={job.end_fade_sec:.3f}[ac]")
    else:
        fc.append(f"[{audio_idx}:a]aformat=sample_rates={sr}:channel_layouts=stereo,"
                  f"atrim=0:{total:.3f},apad=whole_dur={total:.3f},"
                  f"afade=t=out:st={max(0.0, total - 0.5):.3f}:d=0.5[ac]")
    alast = "ac"
    if job.extra_audio:
        mix_in = []
        if job.duck_expr:
            fc.append(f"[ac]{gain_outside(job.speech_spans, expr=job.duck_expr)}[ad]")
            mix_in.append("[ad]")
        elif job.duck_db is not None:
            fc.append(f"[ac]{gain_outside(job.speech_spans, db=job.duck_db)}[ad]")
            mix_in.append("[ad]")
        else:
            mix_in.append("[ac]")
        for k, ((_, st, en, db), idx) in enumerate(zip(job.extra_audio, extra_idx, strict=True)):
            fc.append(f"[{idx}:a]aresample={sr},aformat=sample_rates={sr}:"
                      f"channel_layouts=stereo,atrim=0:{en - st:.3f},volume={db}dB,adelay={int(st * 1000)}:all=1[x{k}]")
            mix_in.append(f"[x{k}]")
        fc.append("".join(mix_in) + f"amix=inputs={len(mix_in)}:duration=first:normalize=0[am]")
        alast = "am"
    if job.two_pass:  # loudness is set afterwards from a measurement of the whole mix (normalize_loudness)
        fc.append(f"[{alast}]aresample={sr},aformat=sample_fmts=s32:channel_layouts=stereo[aout]")
        acodec = ["-c:a", "pcm_s24le"]
    else:
        fc.append(f"[{alast}]loudnorm=I={ld['lufs_target']}:TP={ld['true_peak']}:LRA={ld['lra']},"
                  f"aresample={sr},aformat=sample_fmts=fltp:channel_layouts=stereo[aout]")
        acodec = ["-c:a", o["acodec"], "-b:a", o["audio_bitrate"]]
    args += ["-filter_complex", ";".join(fc), "-map", f"[{vlast}]", "-map", "[aout]",
             "-c:v", o["vcodec"], "-preset", o["preset"], "-crf", str(o["crf"]), "-pix_fmt", o["pix_fmt"],
             "-r", str(fps), *acodec, "-ar", str(sr), "-t", f"{total:.3f}"]
    if not job.two_pass:
        args += ["-movflags", "+faststart"]
    return args + [str(job.mix_path)]


def capped(cmd: list[str]) -> list[str]:
    """An ffmpeg command held to the configured thread count (render.ffmpeg_threads).

    One render or QA pass then cannot take the whole host. The cap covers the filter graph threads (global), each
    input's decoder (before every -i) and the encoder (before the output, the last argument). Other commands, or
    the cap off: unchanged."""
    if not cmd or cmd[0] != "ffmpeg":
        return cmd
    from app.core.rules import load_settings

    rs = load_settings("render")
    t = rs.get("ffmpeg_threads") if "ffmpeg_threads" in rs.items else None
    if not t or not t.get("enabled"):
        return cmd
    n = str(int(t["threads"]))
    out = ["ffmpeg", "-filter_complex_threads", n, "-filter_threads", n]
    for a in cmd[1:-1]:
        if a == "-i":
            out += ["-threads", n]
        out.append(a)
    return out + ["-threads", n, cmd[-1]]


def run(cmd: list[str]) -> None:
    p = subprocess.run(capped(cmd), capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {p.stderr[-1500:]}")


def loudnorm_stats(path: Path, ld: dict) -> dict:
    """First pass: whole-file loudness of the mix (ffmpeg loudnorm analysis, ITU-R BS.1770 / EBU R128)."""
    p = subprocess.run(["ffmpeg", "-nostats", "-hide_banner", "-i", str(path), "-map", "0:a", "-af",
                        f"loudnorm=I={ld['lufs_target']}:TP={ld['true_peak']}:LRA={ld['lra']}:print_format=json",
                        "-f", "null", "-"], capture_output=True, text=True)
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p.stderr)
    if m is None:
        raise RuntimeError(f"loudness analysis failed: {p.stderr[-800:]}")
    d = json.loads(m.group(0))
    return {"input_i": float(d["input_i"]), "input_tp": float(d["input_tp"]), "input_lra": float(d["input_lra"])}


def two_pass_filter(stats: dict, ld: dict, sample_rate: int, makeup_db: float = 0.0) -> tuple[str, dict]:
    """Second pass: one static gain to the target (no gain riding, so music does not pump). If that gain would push
    the peaks above the ceiling (true_peak - limiter_headroom_db), a peak limiter without auto-levelling catches
    them; correct_true_peak removes any remaining overshoot after AAC encoding. makeup_db is extra gain into the
    limiter for the loudness it took away (limiter_makeup)."""
    gain = round(ld["lufs_target"] - stats["input_i"] + makeup_db, 2)
    ceiling = ld["true_peak"] - ld["limiter_headroom_db"]
    lim = ld["limiter"]
    chain = [f"volume={gain:.2f}dB"]
    limited = stats["input_tp"] + gain > ceiling
    if limited:
        # the limiter runs oversampled so it catches inter-sample (true) peaks; at the output rate it held the sample
        # peak at the ceiling but AAC decoding showed +3.2 dBTP, and the true-peak correction then cut 4.9 dB
        chain += [f"aresample={sample_rate * lim['oversample']}", "aformat=sample_fmts=dbl",
                  f"alimiter=limit={10 ** (ceiling / 20):.4f}:attack={lim['attack_ms']}:release={lim['release_ms']}"
                  ":level=disabled"]
    chain += [f"aresample={sample_rate}", "aformat=sample_fmts=fltp:channel_layouts=stereo"]
    return ",".join(chain), {"mode": "two_pass", "measured_lufs": stats["input_i"],
                             "measured_true_peak": stats["input_tp"], "gain_db": gain, "limiter": limited,
                             "makeup_db": makeup_db}


def limiter_makeup(makeup_db: float, measured_lufs: float | None, ld: dict) -> float | None:
    """Next make-up gain into the limiter, or None to stop. The limiter lowers the integrated loudness of peaky
    audio (game sound limited by about 7 dB can end at -15.6 LUFS); the measured shortfall is
    added to the gain, at most limiter.makeup.max_db in total."""
    mk = ld["limiter"]["makeup"]
    if measured_lufs is None or makeup_db >= mk["max_db"]:
        return None
    short = ld["lufs_target"] - measured_lufs
    if short <= mk["tolerance_lu"]:
        return None
    return round(min(mk["max_db"], makeup_db + short), 2)


def effective_lufs(measured: dict, ld: dict) -> float | None:
    """Loudness after correct_true_peak: a true peak above the ceiling will be cut by the overshoot plus margin."""
    i, tp = measured.get("integrated_lufs"), measured.get("true_peak_dbfs")
    if i is None:
        return None
    over = 0.0 if tp is None or tp <= ld["true_peak"] else tp - ld["true_peak"] + ld["true_peak_margin_db"]
    return i - over


def normalize_loudness(mix: Path, out: Path, cfg: dict) -> dict:
    """Two-pass loudness: measure the whole mix, then apply a static gain (video stream copied). When the limiter
    ran, the output is measured and the gain raised by the shortfall (limiter_makeup), at most makeup.rounds times;
    the round closest to the target after true-peak correction is kept (heavier limiting of short bursts can lower
    the gated loudness instead of raising it)."""
    o, ld = cfg["output"], cfg["loudness"]
    stats = loudnorm_stats(mix, ld)
    makeup, rnd, best = 0.0, 0, None
    while True:
        af, info = two_pass_filter(stats, ld, o["sample_rate"], makeup)
        dst = out if rnd == 0 else out.with_name(f"{out.stem}_r{rnd}{out.suffix}")
        run(["ffmpeg", "-y", "-v", "error", "-i", str(mix), "-map", "0:v", "-map", "0:a", "-c:v", "copy",
             "-af", af, "-c:a", o["acodec"], "-b:a", o["audio_bitrate"], "-ar", str(o["sample_rate"]),
             "-movflags", "+faststart", str(dst)])
        if not info["limiter"]:
            best = (dst, info)
            break
        eff = effective_lufs(measure_loudness(dst), ld)
        miss = abs(ld["lufs_target"] - eff) if eff is not None else float("inf")
        if best is None or miss < best[2]:
            if best is not None:
                best[0].unlink(missing_ok=True)
            best = (dst, {**info, "makeup_rounds": rnd}, miss)
        else:  # more limiting did not help: keep the best round
            dst.unlink(missing_ok=True)
            break
        nxt =limiter_makeup(makeup, eff, ld) if rnd < ld["limiter"]["makeup"]["rounds"] else None
        if nxt is None:
            break
        makeup, rnd = nxt, rnd + 1
    if best[0] != out:
        best[0].replace(out)
    mix.unlink(missing_ok=True)
    return {"makeup_rounds": 0, **best[1], "makeup_tried_db": makeup}


def correct_true_peak(path: Path, cfg: dict, measured: dict, rounds: int = 2) -> dict:
    """Single-pass loudnorm plus AAC encoding can overshoot the true-peak ceiling. If it does, lower the audio gain
    by the overshoot plus a margin (video stream copied) and measure again; the loudness drop stays small."""
    o, ld = cfg["output"], cfg["loudness"]
    for _ in range(rounds):
        tp = measured.get("true_peak_dbfs")
        if tp is None or tp <= ld["true_peak"]:
            break
        gain = ld["true_peak"] - tp - ld["true_peak_margin_db"]
        tmp = path.with_name(path.stem + "_tp" + path.suffix)
        run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-map", "0:v", "-map", "0:a", "-c:v", "copy",
             "-af", f"volume={gain:.2f}dB", "-c:a", o["acodec"], "-b:a", o["audio_bitrate"],
             "-ar", str(o["sample_rate"]), "-movflags", "+faststart", str(tmp)])
        tmp.replace(path)
        total_gain = round(gain + measured.get("true_peak_gain_db", 0), 2)
        measured = {**measure_loudness(path), "true_peak_gain_db": total_gain}
    return measured


def segment_lufs(path: Path, start: float, dur: float, pre: str = "") -> float | None:
    """Integrated loudness (LUFS, gated) of a source's sound between start and start + dur, after the filter `pre`
    (the speaker's cleaned sound is levelled by a static gain from this measure)."""
    chain = f"{pre}," if pre else ""
    p = subprocess.run(["ffmpeg", "-nostats", "-ss", f"{max(0.0, start):.3f}", "-t", f"{dur:.3f}", "-i", str(path),
                        "-map", "0:a", "-af", f"{chain}ebur128=peak=none", "-f", "null", "-"],
                       capture_output=True, text=True)
    tail = p.stderr[p.stderr.rfind("Summary:"):]
    i = re.search(r"I:\s+(-?[\d.]+) LUFS", tail)
    v = float(i.group(1)) if i else None
    return v if v is not None and v > -70.0 else None  # EBU R128 absolute gate (-70 LUFS): nothing measurable


def measure_loudness(path: Path) -> dict:
    """Integrated loudness (LUFS) and true peak via the ebur128 filter."""
    p = subprocess.run(["ffmpeg", "-nostats", "-i", str(path), "-filter_complex", "ebur128=peak=true", "-f", "null",
                        "-"], capture_output=True, text=True)
    tail = p.stderr[p.stderr.rfind("Summary:"):]
    i = re.search(r"I:\s+(-?[\d.]+) LUFS", tail)
    tp = re.search(r"Peak:\s+(-?[\d.]+) dBFS", tail)
    return {"integrated_lufs": float(i.group(1)) if i else None, "true_peak_dbfs": float(tp.group(1)) if tp else None}
