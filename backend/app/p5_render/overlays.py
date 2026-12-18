"""Drawing primitives shared by the text styles (textstyle.py), the end card (endcard.py) and the visual layout.

Colours with brand tokens, open-licence fonts with a glyph fallback, tracked text, soft shadows, gradients and glows.
Pure Pillow code (spec: F3x design §7)."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from app.core.rules import load_settings
from app.p5_render.ffmpeg import wrap
from app.p5_render.style import brand_color, font_path


@dataclass
class Layer:
    """A still PNG layer (kept for callers that need a single image)."""
    path: Path
    box: tuple[int, int, int, int]

    def as_dict(self) -> dict:
        return {"file": self.path.name, "box": list(self.box)}


def rgba(color: str, alpha: float = 1.0, brand: dict | None = None) -> tuple[int, int, int, int]:
    """'#rrggbb' / '#rgb' / 'white' / 'black' / brand token → RGBA."""
    if brand is not None:
        color = brand_color(brand, color) or "#FFFFFF"
    named = {"white": "#FFFFFF", "black": "#000000"}
    c = named.get(str(color).lower(), color).lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16), int(round(255 * max(0.0, min(1.0, alpha))))


def language_of(lang: str | None) -> str:
    """A supported brief language (text_styles.json languages), else the default."""
    lcfg = load_settings("text_styles").get("languages")
    return lang if lang in lcfg["supported"] else lcfg["default"]


def name_key(word: str) -> str:
    """A word compared without case and without the dotted/dotless i distinction (Kivi = KIVI = KİVİ)."""
    return "".join({"İ": "i", "I": "i", "ı": "i"}.get(c, c) for c in word).lower()


def _upper_one(text: str, lang: str | None) -> str:
    m = load_settings("text_styles").get("languages")["upper_map"].get(language_of(lang), {})
    return "".join(m.get(c, c) for c in text).upper() if m else text.upper()


def upper_for(text: str, lang: str | None, keep: list[str] | tuple[str, ...] | None = None) -> str:
    """Language-aware upper case (Unicode SpecialCasing): in Turkish i → İ (ı → I is already str.upper). Words of
    the `keep` names (product, brand: text_styles.json languages.protected_names) are upper-cased with the names'
    case_rule instead, so a name keeps its own casing; a suffix after an apostrophe is a separate word and follows
    the language (Kivi'yi → KIVI'Yİ)."""
    if not keep:
        return _upper_one(text, lang)
    keys = {name_key(w) for n in keep if n for w in re.findall(r"\w+", n)}
    rule = load_settings("text_styles").get("languages")["protected_names"]["case_rule"]
    return "".join(_upper_one(t, rule if name_key(t) in keys else lang) for t in re.split(r"(\w+)", text))


def lower_for(text: str, lang: str | None) -> str:
    """Language-aware lower case: in Turkish I → ı and İ → i (str.lower gives i and i + combining dot)."""
    m = load_settings("text_styles").get("languages")["lower_map"].get(language_of(lang), {})
    return "".join(m.get(c, c) for c in text).lower() if m else text.lower()


def apply_case(text: str, mode: str | None, lang: str | None = None,
               keep: list[str] | tuple[str, ...] | None = None) -> str:
    return upper_for(text, lang, keep) if mode == "upper" else text


@lru_cache(maxsize=256)
def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(font_path(name)), max(8, int(size)))


def _sig(f: ImageFont.FreeTypeFont, ch: str) -> tuple:
    m = f.getmask(ch)
    return m.size, bytes(Image.Image()._new(m).tobytes())


@lru_cache(maxsize=64)
def _notdef(name: str) -> tuple:
    return _sig(font(name, 40), chr(0xE000))


def has_glyphs(name: str, text: str) -> bool:
    """False when a character of `text` would be drawn as the font's .notdef box (e.g. Turkish letters in a
    display font)."""
    f = font(name, 40)
    nd = _notdef(name)
    return all(ch.isspace() or _sig(f, ch) != nd for ch in set(text))


def text_len(f: ImageFont.FreeTypeFont, text: str, tracking: float = 0.0) -> float:
    if not tracking or len(text) < 2:
        return f.getlength(text)
    return sum(f.getlength(ch) for ch in text) + tracking * f.size * (len(text) - 1)


def draw_text(d: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, f: ImageFont.FreeTypeFont, fill,
              tracking: float = 0.0, stroke: int = 0, stroke_fill=None) -> None:
    """Left/ascender anchored text; with tracking the characters are placed one by one."""
    x, y = xy
    if not tracking:
        d.text((x, y), text, font=f, anchor="la", fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
        return
    for ch in text:
        d.text((x, y), ch, font=f, anchor="la", fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
        x += f.getlength(ch) + tracking * f.size


def fit_lines(text: str, font_name: str, size: int, max_chars: int, max_w: int, tracking: float = 0.0,
              min_px: int = 12, step: float = 0.94, max_lines: int = 0) -> tuple[list[str], ImageFont.FreeTypeFont]:
    """Balanced lines of at most max_chars; the font shrinks until the widest line fits max_w. With `max_lines` (a
    cap): a text that wraps into more lines is wrapped into the fewest longer lines within the cap,
    and a text too wide at a size is re-wrapped into shorter lines (up to the cap) at that same size, so the size
    drops only when no such wrap fits."""
    base = wrap(text, max_chars).split("\n")
    longest = max((len(w) for w in text.split()), default=1)
    cands = [base]
    if max_lines:
        if len(base) > max_lines:
            c = next(c for c in range(max_chars + 1, len(text) + 2) if len(wrap(text, c).split("\n")) <= max_lines)
            cands = [wrap(text, c).split("\n")]
        for c in range(max_chars - 1, longest - 1, -1):
            cand = wrap(text, c).split("\n")
            if len(cand) > max_lines:
                break
            cands.append(cand)
    while True:
        f = font(font_name, size)
        lines = next((ls for ls in cands if max(text_len(f, ln, tracking) for ln in ls) <= max_w), None)
        if lines is not None or size <= min_px:
            return lines or cands[0], f
        size = max(min_px, int(size * step))


def soft_shadow(src: Image.Image, alpha: float, dx: int, dy: int, blur: int) -> Image.Image:
    """Shadow image of the alpha of `src` (same size)."""
    a = src.getchannel("A").point(lambda v: int(v * alpha))
    sh = Image.new("RGBA", src.size, (0, 0, 0, 0))
    sh.putalpha(a)
    sh = ImageChops.offset(sh, dx, dy)
    return sh.filter(ImageFilter.GaussianBlur(blur)) if blur > 0 else sh


def with_shadow(img: Image.Image, shadow: dict | None, size: int) -> Image.Image:
    if not shadow or shadow.get("alpha", 0) <= 0:
        return img
    off = int(round(shadow["offset_share"] * size))
    sh = soft_shadow(img, shadow["alpha"], off, off, int(round(shadow["blur_share"] * size)))
    sh.alpha_composite(img)
    return sh


def multiply_alpha(img: Image.Image, alpha: float) -> Image.Image:
    if alpha >= 0.999:
        return img
    out = img.copy()
    out.putalpha(img.getchannel("A").point(lambda v: int(v * max(0.0, alpha))))
    return out


def linear_gradient(size: tuple[int, int], c0: tuple, c1: tuple, angle: float, start: float = 0.0) -> Image.Image:
    """RGBA gradient from c0 to c1 along `angle` degrees (90 = top → bottom, 0 = left → right); `start` keeps c0 up
    to that share of the way."""
    W, H = size
    small = (max(2, W // 8), max(2, H // 8))
    rad = math.radians(angle)
    ux, uy = math.cos(rad), math.sin(rad)
    proj = [x * ux + y * uy for x in (0, small[0]) for y in (0, small[1])]
    lo, hi = min(proj), max(proj)
    img = Image.new("RGBA", small)
    px = img.load()
    for y in range(small[1]):
        for x in range(small[0]):
            t = ((x * ux + y * uy) - lo) / max(1e-6, hi - lo)
            t = 0.0 if t <= start else (t - start) / max(1e-6, 1 - start)
            px[x, y] = tuple(int(round(a + (b - a) * t)) for a, b in zip(c0, c1, strict=True))
    return img.resize((W, H), Image.BILINEAR)


def radial_glow(size: tuple[int, int], color: tuple, center: tuple[float, float], radius_share: float) -> Image.Image:
    W, H = size
    r = radius_share * min(W, H)
    cx, cy = center[0] * W, center[1] * H
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).ellipse((cx - r / 2, cy - r / 2, cx + r / 2, cy + r / 2), fill=color[3])
    mask = mask.filter(ImageFilter.GaussianBlur(r / 3))
    img = Image.new("RGBA", (W, H), color[:3] + (0,))
    img.putalpha(mask)
    return img


def rounded_mask(size: tuple[int, int], radius: int) -> Image.Image:
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius=radius, fill=255)
    return m


def cover(img: Image.Image, w: int, h: int, anchor: float = 0.5) -> Image.Image:
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, round(img.width * s)), max(h, round(img.height * s))
    img = img.resize((nw, nh), Image.LANCZOS)
    x = round((nw - w) * min(max(anchor, 0.0), 1.0))
    y = round((nh - h) / 2)
    return img.crop((x, y, x + w, y + h))


def place(canvas: Image.Image, sprite: Image.Image, cx: float, cy: float, scale: float = 1.0, alpha: float = 1.0,
          rotate: float = 0.0) -> None:
    """Composite `sprite` centred at (cx, cy) with scale, rotation and opacity."""
    if alpha <= 0.001 or scale <= 0.01:
        return
    sp = sprite
    if abs(scale - 1.0) > 1e-3:
        sp = sp.resize((max(1, round(sp.width * scale)), max(1, round(sp.height * scale))), Image.BICUBIC)
    if rotate:
        sp = sp.rotate(rotate, resample=Image.BICUBIC, expand=True)
    sp = multiply_alpha(sp, alpha)
    composite_at(canvas, sp, int(round(cx - sp.width / 2)), int(round(cy - sp.height / 2)))


def composite_at(canvas: Image.Image, sp: Image.Image, x: int, y: int) -> None:
    """alpha_composite that accepts positions partly outside the canvas."""
    x0, y0 = max(0, -x), max(0, -y)
    x1, y1 = min(sp.width, canvas.width - x), min(sp.height, canvas.height - y)
    if x1 <= x0 or y1 <= y0:
        return
    canvas.alpha_composite(sp.crop((x0, y0, x1, y1)) if (x0, y0, x1, y1) != (0, 0, sp.width, sp.height) else sp,
                           (x + x0, y + y0))
