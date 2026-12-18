"""On-screen text styles from text_styles.json (spec: F3x design §13).

Covers the layout of one headline into words and lines, the key word (user markup → product name → longest content
word; code decides), the frame timeline of the entry and exit animation, and the drawing of each state. Pure apart
from writing the PNG sequence.

Backgrounds: none, box (one rounded box), line_pills (one pill per line), tape (brand strips per line), band (soft
full-width band). A headline without its own plate that sits over the picture gets a soft dark top scrim
(over_picture_scrim). Emphasis: colour or box behind the key word. Animations: none, fade, slide_up, pop, wipe,
word_reveal, word_highlight (karaoke), typewriter, slam.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from app.core.rules import Settings, load_settings
from app.p5_render.anim import (
    SeqLayer,
    ease_in_out,
    ease_out_back,
    ease_out_cubic,
    frames_of,
    write_sequence,
)
from app.p5_render.overlays import (
    apply_case,
    draw_text,
    fit_lines,
    has_glyphs,
    language_of,
    lower_for,
    multiply_alpha,
    place,
    rgba,
    soft_shadow,
    text_len,
    with_shadow,
)

BOXED = ("box", "line_pills", "tape")
SIMPLE_IN = ("fade", "slide_up", "pop", "wipe")


@dataclass(frozen=True)
class TextState:
    alpha: float = 1.0
    dy: int = 0
    scale: float = 1.0
    words: int = -1  # visible words (-1 = all)
    last_alpha: float = 1.0  # opacity of the newest visible word
    last_scale: float = 1.0  # word_pop: scale of the newest visible word about its centre
    chars: int = -1  # visible characters (-1 = all)
    active: int = -1  # highlighted word (-1 = none)
    wipe: float = 1.0  # revealed width share


@dataclass
class Word:
    text: str
    line: int
    x: float  # from the left of its line
    w: float
    emph: bool


@dataclass
class TextLayout:
    words: list[Word]
    font: ImageFont.FreeTypeFont
    font_name: str
    lh: int
    ink_top: int
    ink_bottom: int
    line_w: list[float]
    block_w: int
    pad_x: int
    pad_y: int
    stroke: int
    bg: str
    fallback: bool
    emphasis: str | None
    tracking: float
    style_px: int = 0  # the style's size before any fit
    floor_px: int = 0  # the smallest size the fit may use

    @property
    def size(self) -> int:
        return self.font.size

    @property
    def floor_met(self) -> bool:
        return self.size >= self.floor_px

    @property
    def n_lines(self) -> int:
        return len(self.line_w)

    @property
    def content_h(self) -> int:
        return (self.n_lines - 1) * self.lh + self.ink_bottom - self.ink_top

    @property
    def box_w(self) -> int:
        return self.block_w + 2 * self.pad_x

    @property
    def box_h(self) -> int:
        return self.content_h + 2 * self.pad_y

    @property
    def n_chars(self) -> int:
        return sum(len(w.text) for w in self.words) + len(self.words) - 1


def _norm(w: str, lang: str | None = None) -> str:
    return re.sub(r"[^\w']", "", lower_for(w, lang))


def split_emphasis(text: str, rule: dict, product: str | None, lang: str | None = None,
                   lang_stopwords: list[str] | None = None) -> tuple[list[str], set[int]]:
    """Words of the text and the indices of the key word(s): words the user wrapped in the markup character, else the
    product name, else the longest content word (ties → the later word). Lower-casing and stopwords follow the brief
    language (text_styles.json languages)."""
    mk = rule["markup"]
    words = text.split()
    marked = {i for i, w in enumerate(words) if mk in w}
    clean = [w.replace(mk, "") for w in words]  # an empty word (a lone marker) is dropped below
    if marked:
        keep = [i for i, w in enumerate(clean) if w]
        return [clean[i] for i in keep], {keep.index(i) for i in marked if i in keep}
    if rule.get("prefer_product_name") and product:
        pw = [_norm(x, lang) for x in product.split()]
        for i in range(len(clean) - len(pw) + 1):
            if [_norm(x, lang) for x in clean[i:i + len(pw)]] == pw:
                return clean, set(range(i, i + len(pw)))
    best = None
    stop = set(rule["stopwords"]) | {lower_for(x, lang) for x in (lang_stopwords or [])}
    for i, w in enumerate(clean):
        n = _norm(w, lang)
        if len(n) >= rule["min_len"] and n not in stop and (best is None or len(n) >= len(_norm(clean[best], lang))):
            best = i
    return clean, ({best} if best is not None else set())


def format_of(canvas: tuple[int, int]) -> str | None:
    """Format key (render.json formats) of a canvas size, else None."""
    return next((k for k, wh in load_settings("render").get("formats").items() if tuple(wh) == tuple(canvas)), None)


def size_floor(fmt: str | None, tcfg: Settings | None = None) -> float | None:
    """Minimum readable headline size of a format, as a share of the canvas short side (text_styles placement
    min_size_share); None for an unknown format (the old shrink-to-fit rule)."""
    tcfg = tcfg or load_settings("text_styles")
    return tcfg.get("placement")["min_size_share"].get(fmt) if fmt else None


def layout_text(text: str, spec: dict, unit: int, max_w: int, over_footage: bool, product: str | None,
                tcfg: Settings | None = None, floor_share: float | None = None) -> TextLayout:
    """Words and lines of one headline at the style's size. A line too wide for max_w is first re-wrapped into up
    to placement.max_lines lines at that size; only if no wrap fits does the size drop, and with `floor_share` never
    below the format floor (or the style's own size if that is smaller), except for a single word wider than the
    box at the floor, which is reported (`floor_met` false)."""
    tcfg = tcfg or load_settings("text_styles")
    pl = tcfg.get("placement")
    lang = language_of(spec.get("lang"))
    words, emph = split_emphasis(text, tcfg.get("emphasis_rule"), product, lang,
                                 tcfg.get("languages")["stopwords"].get(lang))
    if spec["emphasis"]["mode"] == "none":
        emph = set()
    elif spec["emphasis"].get("max_words") and len(emph) > spec["emphasis"]["max_words"]:
        emph = set(sorted(emph)[: spec["emphasis"]["max_words"]])  # one highlighted word per text
    shown = [apply_case(w, spec["case"], lang, spec.get("keep_case")) for w in words]
    fname, fallback = spec["font"], False
    if not has_glyphs(fname, " ".join(shown)):
        fname, fallback = pl["fallback_font"], True
    bg = spec["background"]
    btype = bg["type"] if (bg["when"] == "always" or over_footage) else "none"
    tracking = float(spec.get("tracking") or 0.0)
    size = int(spec["size_share"] * unit)
    stroke_share = spec["stroke_share"]
    pad_share = bg["pad_x_share"] if btype in BOXED else 0.0
    usable = max_w - 2 * int(pad_share * size) - 2 * int(stroke_share * size)
    style_px = size
    floor_px = int(min(floor_share, spec["size_share"]) * unit) if floor_share else pl["min_font_px"]
    joined = " ".join(shown)
    lines, f = fit_lines(joined, fname, size, spec["max_line_chars"], usable, tracking, floor_px, pl["shrink_step"],
                         pl["max_lines"] if floor_share else 0)
    if floor_share and max(text_len(f, ln, tracking) for ln in lines) > usable:
        # a single word wider than the box even at the floor: smaller than the floor rather than off the screen
        lines, f = fit_lines(joined, fname, f.size, spec["max_line_chars"], usable, tracking, pl["min_font_px"],
                             pl["shrink_step"], pl["max_lines"])
    size = f.size
    pad_x = int(bg["pad_x_share"] * size) if btype in BOXED else 0
    pad_y = int(bg["pad_y_share"] * size) if btype in BOXED else 0
    stroke = int(round(stroke_share * size))
    asc, desc = f.getmetrics()
    lh = int(round((asc + desc) * spec["line_spacing"]))
    ink_top = f.getbbox("H", anchor="la")[1]
    ink_bottom = max(max(f.getbbox(ln, anchor="la")[3] for ln in lines), asc)
    space = text_len(f, " ") + tracking * size
    out: list[Word] = []
    widths: list[float] = []
    k = 0
    for li, ln in enumerate(lines):
        x = 0.0
        for j, w in enumerate(ln.split()):
            ww = text_len(f, w, tracking)
            out.append(Word(w, li, x, ww, k in emph))
            x += ww + (space if j < len(ln.split()) - 1 else 0)
            k += 1
        widths.append(x)
    em = " ".join(w.text for w in out if w.emph) or None
    return TextLayout(out, f, fname, lh, ink_top, ink_bottom, widths, int(math.ceil(max(widths))), pad_x, pad_y,
                      stroke, btype, fallback, em, tracking, style_px, floor_px)


def _margin(lay: TextLayout, spec: dict) -> int:
    sh = spec.get("shadow") or {}
    ext = int((sh.get("offset_share", 0) + 2 * sh.get("blur_share", 0)) * lay.size) if sh else 0
    return lay.stroke + ext + int(0.12 * lay.size) + 4


def draw_block(lay: TextLayout, spec: dict, brand: dict, st: TextState) -> Image.Image:
    """The text block (background, emphasis, words) of one animation state, centred in its own sprite."""
    m = _margin(lay, spec)
    W, H = lay.box_w + 2 * m, lay.box_h + 2 * m
    ox, oy = m + lay.pad_x, m + lay.pad_y - lay.ink_top
    bg = spec["background"]
    layers: list[Image.Image] = []
    if lay.bg in BOXED:
        shape = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(shape)
        fill = rgba(bg["color"], bg["alpha"], brand)
        if lay.bg == "box":
            d.rounded_rectangle((m, m, m + lay.box_w, m + lay.box_h), radius=int(bg["radius_share"] * lay.lh),
                                fill=fill)
        else:
            for li, lw in enumerate(lay.line_w):
                lx = ox + (lay.block_w - lw) / 2
                ly = oy + li * lay.lh
                y0, y1 = ly + lay.ink_top - lay.pad_y, ly + lay.ink_bottom + lay.pad_y
                d.rounded_rectangle((lx - lay.pad_x, y0, lx + lw + lay.pad_x, y1),
                                    radius=int(bg["radius_share"] * (y1 - y0)), fill=fill)
        if bg.get("shadow_alpha", 0) > 0:
            off = max(2, int(0.06 * lay.size))
            layers.append(soft_shadow(shape, bg["shadow_alpha"], 0, off, max(2, int(0.12 * lay.size))))
        layers.append(shape)
    base_color = bg.get("text_color") if lay.bg in BOXED and bg.get("text_color") else spec["color"]
    em = spec["emphasis"]
    anim = spec["animation"]
    text = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    last = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    td, ld = ImageDraw.Draw(text), ImageDraw.Draw(last)
    stroke_fill = rgba(spec["stroke_color"], 1.0, brand)
    visible = len(lay.words) if st.words < 0 else st.words
    chars_left = 10 ** 6 if st.chars < 0 else st.chars
    hp = max(2, int(0.14 * lay.size))
    for i, w in enumerate(lay.words[:visible]):
        if chars_left <= 0:
            break
        s = w.text[:chars_left]
        chars_left -= len(w.text) + 1
        lx = ox + (lay.block_w - lay.line_w[w.line]) / 2 + w.x
        ly = oy + w.line * lay.lh
        newest = st.words >= 0 and i == visible - 1 and (st.last_alpha < 1 or st.last_scale != 1)
        d = ld if newest else td
        if newest:
            pivot = (lx + text_len(lay.font, s, lay.tracking) / 2, ly + (lay.ink_top + lay.ink_bottom) / 2)
        color = base_color
        box = None
        if st.active >= 0:
            if i == st.active:
                box, color = anim["highlight"], anim["highlight_text"]
        elif w.emph and em["mode"] == "color":
            color = em["color"]
        elif w.emph and em["mode"] == "box":
            box, color = em["color"], em["text_color"]
        if box is not None:
            sw = text_len(lay.font, s, lay.tracking)
            d.rounded_rectangle((lx - hp, ly + lay.ink_top - hp, lx + sw + hp, ly + lay.ink_bottom + hp),
                                radius=int(0.22 * lay.lh), fill=rgba(box, 1.0, brand))
        draw_text(d, (lx, ly), s, lay.font, rgba(color, 1.0, brand), lay.tracking,
                  0 if box is not None else lay.stroke, stroke_fill)  # a boxed word needs no outline
    if st.words >= 0 and (st.last_alpha < 1 or st.last_scale != 1):
        if st.last_scale != 1:  # scale the newest word about its centre (affine maps output → input)
            k = 1.0 / st.last_scale
            cx, cy = pivot
            last = last.transform(last.size, Image.AFFINE, (k, 0, cx - k * cx, 0, k, cy - k * cy),
                                  resample=Image.BICUBIC)
        text.alpha_composite(multiply_alpha(last, st.last_alpha))
    if lay.bg in ("none", "band"):
        text = with_shadow(text, spec.get("shadow"), lay.size)
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for im in layers:
        out.alpha_composite(im)
    out.alpha_composite(text)
    if st.wipe < 1:
        mask = Image.new("L", (W, H), 0)
        ImageDraw.Draw(mask).rectangle((0, 0, int(W * st.wipe), H), fill=255)
        a = out.getchannel("A")
        out.putalpha(Image.composite(a, mask, mask))
    return out


def band_image(canvas: tuple[int, int], cy: float, lay: TextLayout, spec: dict, brand: dict,
               alpha: float) -> Image.Image:
    """Soft full-width band behind the text: opaque in the middle, fading out above and below."""
    W, H = canvas
    bg = spec["background"]
    half = lay.box_h / 2 + 0.5 * lay.size
    feather = 0.9 * lay.size
    col = rgba(bg["color"], 1.0, brand)
    a_max = bg["alpha"] * alpha
    col_img = Image.new("L", (1, H), 0)
    px = col_img.load()
    for y in range(H):
        dist = abs(y - cy)
        v = 1.0 if dist <= half else max(0.0, 1 - (dist - half) / feather)
        px[0, y] = int(255 * a_max * ease_in_out(v))
    img = Image.new("RGBA", (W, H), col[:3] + (0,))
    img.putalpha(col_img.resize((W, H)))
    return img


def _r(x: float) -> float:
    return round(x, 3)


def timeline(anim: dict, pacing: dict, n_words: int, n_chars: int, total: int, fps: int, first: bool,
             slide_px: int, tail_frames: int | None = None) -> tuple[list[tuple[TextState, int]], str]:
    """Frame runs of one layer of `total` frames; returns (runs, effective entry animation). The first layer of the
    video shows its text on frame 0: simple entries are skipped and reveals start with the first word. With
    `tail_frames` (PQ-3) the exit fade is not taken out of the layer: the `total` frames stay readable after
    the entry and `tail_frames` fade frames follow them (0 = the text leaves with a hard cut)."""
    kind = anim["in"]
    if first and kind in SIMPLE_IN:  # the hook is readable on frame 0 and still enters: it settles
        kind = "settle" if anim.get("first_settle_from", 1.0) > 1.0 else "none"
    if kind == "word_pop" and n_words <= 1:
        kind = "pop" if not first else ("settle" if anim.get("first_settle_from", 1.0) > 1.0 else "none")
    if tail_frames is None:
        out_n = frames_of(anim["out_sec"], fps) if anim.get("out") == "fade" else 0
        out_n = min(out_n, int(total * pacing["out_max_share"]))
        body = total - out_n
    else:
        out_n = tail_frames if anim.get("out") == "fade" else 0
        body = total
    runs: list[tuple[TextState, int]] = []
    if kind in SIMPLE_IN:
        n_in = min(frames_of(anim["in_sec"], fps), int(body * pacing["in_max_share"]))
        for k in range(n_in):
            p = k / max(1, n_in)
            e = ease_out_cubic(p)
            if kind == "fade":
                st = TextState(alpha=_r(e))
            elif kind == "slide_up":
                st = TextState(alpha=_r(e), dy=int(round(slide_px * (1 - e))))
            elif kind == "pop":
                grow = ease_out_back(p, anim["overshoot"])
                st = TextState(alpha=_r(min(1.0, p * 3)), scale=_r(anim["pop_from"] + (1 - anim["pop_from"]) * grow))
            else:
                st = TextState(wipe=_r(ease_in_out(p)))
            runs.append((st, 1))
    elif kind == "settle":  # fully opaque from frame 0, a little large, eases to its size
        n_in = min(frames_of(anim["first_settle_sec"], fps), int(body * pacing["in_max_share"]))
        frm = anim["first_settle_from"]
        for k in range(n_in):
            runs.append((TextState(scale=_r(frm + (1 - frm) * ease_out_cubic(k / max(1, n_in)))), 1))
    elif kind == "word_pop" and n_words > 1:  # word_reveal timing, each new word pops in
        per = min(max(anim["word_sec"], pacing["word_sec_min"]), pacing["word_sec_max"])
        span = pacing["reveal_max_share"] * body / fps
        if per * n_words > span:
            per = max(pacing["word_sec_min"], span / n_words)
        fpw = max(1, int(round(per * fps)))
        fade_n = max(1, min(pacing["word_fade_frames"], fpw))
        frm, ov = anim["word_pop_from"], anim["word_pop_overshoot"]
        for i in range(n_words):
            for k in range(fpw):  # the last word keeps popping after it is fully opaque: readable (scale only)
                if first and i == 0:
                    runs.append((TextState(words=1), 1))
                    continue
                p = (k + 1) / fpw
                la = 1.0 if k >= fade_n else _r(ease_out_cubic((k + 1) / fade_n))
                sc = _r(frm + (1 - frm) * ease_out_back(min(1.0, p), ov))
                runs.append((TextState(words=i + 1, last_alpha=la, last_scale=sc), 1))
    elif kind == "slam":  # lands from large to its size; on the first layer it starts readable (frame 0)
        n_in = min(frames_of(anim["in_sec"], fps), int(body * pacing["in_max_share"]))
        frm = anim["slam_first_from"] if first else anim["slam_from"]
        for k in range(n_in):
            p = (k + 1) / max(1, n_in) if first else k / max(1, n_in)
            e = ease_out_cubic(p)
            runs.append((TextState(alpha=1.0 if first else _r(min(1.0, 0.35 + 2 * p)), scale=_r(frm + (1 - frm) * e)),
                         1))
    elif kind == "word_reveal" and n_words > 1:
        per = min(max(anim["word_sec"], pacing["word_sec_min"]), pacing["word_sec_max"])
        span = pacing["reveal_max_share"] * body / fps
        if per * n_words > span:
            per = max(pacing["word_sec_min"], span / n_words)
        fpw = max(1, int(round(per * fps)))
        fade_n = max(1, min(pacing["word_fade_frames"], fpw))
        for i in range(n_words - 1):
            for k in range(fpw):
                la = 1.0 if (first and i == 0) or k >= fade_n else _r(ease_out_cubic((k + 1) / fade_n))
                runs.append((TextState(words=i + 1, last_alpha=la), 1))
        for k in range(fade_n):
            runs.append((TextState(words=n_words, last_alpha=_r(ease_out_cubic((k + 1) / fade_n))), 1))
    elif kind == "typewriter":
        cps = anim["chars_per_sec"]
        span = pacing["reveal_max_share"] * body / fps
        if n_chars / cps > span:
            cps = n_chars / max(span, 1e-3)
        n = int(math.ceil(n_chars / cps * fps))
        for k in range(n):
            runs.append((TextState(chars=min(n_chars, max(1, int(math.ceil((k + 1) / fps * cps))))), 1))
    elif kind == "word_highlight":
        n_in = 0 if first else min(frames_of(anim["in_sec"], fps), int(body * pacing["in_max_share"]))
        for k in range(n_in):
            runs.append((TextState(alpha=_r(ease_out_cubic(k / max(1, n_in)))), 1))
        per = (body - n_in) * pacing["highlight_share"] / fps / max(1, n_words)
        per = min(max(per, pacing["word_sec_min"]), pacing["word_sec_max"] * 2)
        fph = max(1, int(round(per * fps)))
        for i in range(n_words):
            runs.append((TextState(active=i), fph))
    elif kind not in ("none", "word_reveal"):
        raise ValueError(f"unknown text animation {kind}")
    used = 0
    trimmed: list[tuple[TextState, int]] = []
    for st, n in runs:
        n = min(n, body - used)
        if n <= 0:
            break
        trimmed.append((st, n))
        used += n
    if body - used > 0:
        trimmed.append((TextState(), body - used))
    for k in range(out_n):
        trimmed.append((TextState(alpha=_r(1 - ease_out_cubic((k + 1) / out_n))), 1))
    return trimmed, kind


def readable(st: TextState, n_words: int) -> bool:
    """A frame on which the whole headline is fully opaque and shown (PQ-3): no entry or exit fade, wipe or
    partial reveal (a highlight or a settling scale keeps it readable)."""
    return (st.alpha >= 0.999 and st.wipe >= 0.999 and st.chars < 0
            and (st.words < 0 or (st.words >= n_words and st.last_alpha >= 0.999)))


def readable_span(runs: list[tuple[TextState, int]], n_words: int) -> tuple[int, int]:
    """(first readable frame, readable frames from there on until the first unreadable one)."""
    k, first, count = 0, None, 0
    for st, n in runs:
        if readable(st, n_words):
            if first is None:
                first = k
            count += n
        elif first is not None:
            break
        k += n
    return (first if first is not None else k), count


def entry_sec(spec: dict, text: str, fps: int, first: bool, tcfg: Settings | None = None) -> float:
    """Seconds before a headline layer is fully readable (its entry animation), for a layer about its reading time
    long: what a layer must run longer than its reading time so the readable part alone meets it (PQ-3)."""
    tcfg = tcfg or load_settings("text_styles")
    n = max(1, frames_of(max(1.0, len(text) / 10), fps))
    runs, _ = timeline(spec["animation"], tcfg.get("pacing"), len(text.split()), len(text), n, fps,
                       first and tcfg.get("placement")["hook_on_first_frame"], 0, tail_frames=0)
    return readable_span(runs, len(text.split()))[0] / fps


def placement(lay: TextLayout, canvas: tuple[int, int], safe: dict, band: tuple[int, int] | None,
              gap_share: float, min_top: int | None = None) -> tuple[float, float]:
    """Centre of the block: in the free strip above a stacked foreground when it fits, else under the top safe edge,
    and never above `min_top` (PQ-9: the top of the headline zone under the game's HUD)."""
    W, H = canvas
    if band is not None and band[1] - band[0] >= lay.box_h:
        return W / 2, (band[0] + band[1]) / 2
    top = safe["top"] * H + gap_share * H
    if min_top is not None:
        top = max(top, float(min_top))
    return W / 2, top + lay.box_h / 2


def luminance(rgb: tuple) -> float:
    """WCAG 2.x relative luminance of an sRGB colour (0–255 channels)."""
    def lin(c: float) -> float:
        c /= 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(c) for c in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast_ratio(a: tuple, b: tuple) -> float:
    """WCAG 2.x contrast ratio of two sRGB colours, 1–21."""
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def scrim_alpha(text_colors: list[tuple], scfg: dict) -> tuple[float, bool]:
    """Opacity of the black scrim so every text colour keeps min_contrast even over pure white footage (the worst
    frame): the scrim darkens white to (1 - a)·255 (sRGB compositing); never below scfg alpha, at most max_alpha.
    Returns (alpha, met)."""
    a = scfg["alpha"]
    for c in text_colors:
        lo, hi = 0.0, 1.0  # smallest a with contrast(c, (1 - a) white) >= min_contrast; monotone in a
        for _ in range(30):
            mid = (lo + hi) / 2
            v = 255 * (1 - mid)
            if contrast_ratio(c, (v, v, v)) >= scfg["min_contrast"]:
                hi = mid
            else:
                lo = mid
        a = max(a, hi)
    met = a <= scfg["max_alpha"] + 1e-9
    return min(math.ceil(a * 1000) / 1000, scfg["max_alpha"]), met  # rounded up: never below the contrast


@dataclass(frozen=True)
class Scrim:
    """Full-width dark gradient behind a headline over the picture: from `top` (the picture's top edge, else a
    fade-in of `lead` px) at `alpha`, held to `hold_to` (under the last line), fading out to `until`."""
    top: int
    lead: int
    hold_to: int
    until: int
    alpha: float
    color: str

    def as_dict(self) -> dict:
        return {"top_px": self.top, "full_from_px": self.top + self.lead, "hold_to_px": self.hold_to,
                "until_px": self.until, "alpha": self.alpha, "color": self.color}


def scrim_geometry(block: tuple[float, float], size: int, picture_top: int | None, floor_y: int,
                   scfg: dict, alpha: float) -> Scrim:
    """Rows of the scrim for a settled block (top, bottom): it starts at the picture's top edge when that edge is
    above the block (and below floor_y: the bar), else lead_share·size above the block with a fade-in."""
    b_top, b_bot = block
    lead = int(scfg["lead_share"] * size)
    if picture_top is not None and floor_y <= picture_top <= b_top:
        top, ramp = int(picture_top), 0
    else:
        top = int(max(floor_y, b_top - lead))
        ramp = int(max(0, b_top - top))
    hold_to = int(math.ceil(b_bot + scfg["below_share"] * size))
    return Scrim(top, ramp, hold_to, hold_to + int(scfg["feather_share"] * size), alpha, scfg["color"])


def scrim_image(canvas: tuple[int, int], sc: Scrim, brand: dict) -> Image.Image:
    W, H = canvas
    col = rgba(sc.color, 1.0, brand)
    column = Image.new("L", (1, H), 0)
    px = column.load()
    for y in range(max(0, sc.top), min(H, sc.until)):
        if y < sc.top + sc.lead:
            v = ease_in_out((y - sc.top + 1) / max(1, sc.lead))
        elif y <= sc.hold_to:
            v = 1.0
        else:
            v = ease_in_out(1 - (y - sc.hold_to) / max(1, sc.until - sc.hold_to))
        px[0, y] = int(math.ceil(255 * sc.alpha * v - 1e-9))  # rounded up: the 8-bit alpha keeps the contrast
    img = Image.new("RGBA", (W, H), col[:3] + (0,))
    img.putalpha(column.resize((W, H)))
    return img


def text_colors(spec: dict, brand: dict, lay: TextLayout) -> list[tuple]:
    """The colours drawn straight on the scrim: the base colour and the key-word colour (a boxed key word has its
    own plate)."""
    out = [rgba(spec["color"], 1.0, brand)]
    if lay.emphasis and spec["emphasis"]["mode"] == "color":
        out.append(rgba(spec["emphasis"]["color"], 1.0, brand))
    return out


def chip_sprite(label: str, d: int, ccfg: dict, brand: dict) -> Image.Image:
    """A round number chip (the step or reason number): brand fill, the number in the brand's on-primary colour,
    never the word "Birinci:"."""
    from app.p5_render.overlays import font

    img = Image.new("RGBA", (d, d), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    dr.ellipse((0, 0, d - 1, d - 1), fill=rgba(ccfg["fill"], 1.0, brand))
    f = font(ccfg["font"], int(d * ccfg["text_share"]))
    box = dr.textbbox((0, 0), label, font=f)
    dr.text(((d - (box[2] - box[0])) / 2 - box[0], (d - (box[3] - box[1])) / 2 - box[1]), label, font=f,
            fill=rgba(ccfg["text_color"], 1.0, brand))
    return with_shadow(img, ccfg.get("shadow"), d)


def chip_place(lay: TextLayout, center: tuple[float, float], canvas: tuple[int, int], side: int,
               ccfg: dict) -> tuple[int, float, float, str]:
    """(diameter, cx, cy, where) of the chip: left of the first line when it fits inside the side margin, else
    centred above the block."""
    d = int(round(lay.size * ccfg["size_of_font"]))
    gap = int(round(lay.size * ccfg["gap_of_font"]))
    x0 = center[0] - lay.box_w / 2
    first_cy = center[1] - lay.box_h / 2 + lay.box_h / max(1, lay.n_lines) / 2
    if x0 - gap - d >= side:
        return d, x0 - gap - d / 2, first_cy, "left of the first line"
    return d, center[0], center[1] - lay.box_h / 2 - gap - d / 2, "above the block"


def render_state(lay: TextLayout, spec: dict, brand: dict, st: TextState, canvas: tuple[int, int],
                 center: tuple[float, float], scrim: Image.Image | None = None,
                 chip: tuple[Image.Image, float, float] | None = None, chip_only: bool = False) -> Image.Image:
    img = Image.new("RGBA", canvas, (0, 0, 0, 0))
    if chip_only and chip is not None:  # the step count alone, where it sits next to a headline
        place(img, chip[0], chip[1], chip[2] + st.dy, st.scale, st.alpha)
        return img
    if scrim is not None:  # static: it fades with the text, it does not slide or scale
        img.alpha_composite(multiply_alpha(scrim, st.alpha))
    if lay.bg == "band":
        img.alpha_composite(band_image(canvas, center[1] + st.dy, lay, spec, brand, st.alpha))
    place(img, draw_block(lay, spec, brand, st), center[0], center[1] + st.dy, st.scale, st.alpha,
          float(spec.get("rotate_deg") or 0.0))
    if chip is not None:  # the chip enters with the text (same scale and opacity)
        place(img, chip[0], chip[1], chip[2] + st.dy, st.scale, st.alpha)
    return img


def text_layer(text: str, spec: dict, brand: dict, canvas: tuple[int, int], safe: dict, band: tuple[int, int] | None,
               over_footage: bool, product: str | None, start: float, end: float, first: bool, fps: int,
               out_dir: Path, name: str, tcfg: Settings | None = None, picture_top: int | None = None,
               floor_y: int = 0, min_top: int | None = None, tail_frames: int | None = None,
               chip: str | None = None, chip_only: bool = False) -> tuple[SeqLayer, dict]:
    """One headline as an animated layer, plus its trace for the edit report (R8). Over the picture, a style
    without its own plate gets the top scrim (from `picture_top`, never above `floor_y`, the bar's bottom).
    With `chip_only`, `text` is only the reference headline that places the chip (the nearest step headline);
    the layer draws the number chip alone, with that headline's entry and position."""
    tcfg = tcfg or load_settings("text_styles")
    W, H = canvas
    side = int(safe["side"] * W)
    pl = tcfg.get("placement")
    floor = size_floor(format_of(canvas), tcfg)
    lay = layout_text(text, spec, min(W, H), W - 2 * side, over_footage, product, tcfg, floor)
    if band is not None and lay.box_h > band[1] - band[0]:
        # the headline keeps its size: taller than the free strip above the foreground, it sits
        # over the picture under the top safe edge with its over-footage background (build_job first grows the
        # strip by moving the picture down where the framing allows)
        band, over_footage = None, True
        lay = layout_text(text, spec, min(W, H), W - 2 * side, over_footage, product, tcfg, floor)
    center = placement(lay, canvas, safe, band, pl["band_gap_share"], min_top)
    total = max(1, frames_of(end - start, fps))
    first_frame = first and pl["hook_on_first_frame"]
    runs, kind = timeline(spec["animation"], tcfg.get("pacing"), len(lay.words), lay.n_chars, total, fps, first_frame,
                          int(spec["animation"]["slide_share"] * H), tail_frames)
    r0, rn = readable_span(runs, len(lay.words))
    scfg = tcfg.get("over_picture_scrim")
    sc, sc_img, sc_met = None, None, None
    if scfg["enabled"] and over_footage and band is None and lay.bg in scfg["backgrounds"]:
        a, sc_met = scrim_alpha(text_colors(spec, brand, lay), scfg)
        sc = scrim_geometry((center[1] - lay.box_h / 2, center[1] + lay.box_h / 2), lay.size, picture_top, floor_y,
                            scfg, a)
        sc_img = scrim_image(canvas, sc, brand)
    chip_info, chip_arg = None, None
    if chip:
        ccfg = tcfg.get("number_chip")
        d, cx, cy, where = chip_place(lay, center, canvas, side, ccfg)
        chip_arg = (chip_sprite(chip[: ccfg["max_chars"]], d, ccfg, brand), cx, cy)
        chip_info = {"label": chip[: ccfg["max_chars"]], "diameter_px": d, "center": [round(cx), round(cy)],
                     "where": where}
    seq = write_sequence(runs, lambda st: render_state(lay, spec, brand, st, canvas, center, sc_img, chip_arg,
                                                       chip_only), out_dir, name, fps, start)
    info = {"text_style": spec["name"], "font": lay.font_name, "font_px": lay.size, "font_fallback": lay.fallback,
            "size": {"style_px": lay.style_px, "floor_px": lay.floor_px, "font_px": lay.size, "lines": lay.n_lines,
                     "floor_met": lay.floor_met, "where": "band" if band is not None else "over the picture"},
            "background": lay.bg, "emphasis": lay.emphasis, "animation": kind,
            "scrim": None if sc is None else {**sc.as_dict(), "min_contrast": scfg["min_contrast"],
                                              "contrast_met_on_white": sc_met},
            "block": [int(center[0] - lay.box_w / 2), int(center[1] - lay.box_h / 2),
                      int(center[0] + lay.box_w / 2), int(center[1] + lay.box_h / 2)],
            "opaque": {"from": round(start + r0 / fps, 3), "to": round(start + (r0 + rn) / fps, 3),
                       "sec": round(rn / fps, 3)},
            "layer": seq.as_dict(), "chip": chip_info}
    return seq, info
