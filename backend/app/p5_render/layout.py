"""Designed layout around the one picture area (PQ-9; spec: F3x design §18.11).

Covers the game's own top HUD located by measurement, the headline zone under it inside the channel safe zone, and
the designed bands (brand-tone gradient, texture, a shadow and a thin line at the picture's edges) drawn once as a
still frame overlay.

Pure functions (numpy, Pillow); build_job decides, FFmpeg only places the still (ffmpeg.py `frame_png`).
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from app.p5_render.overlays import rgba
from app.p5_render.style import font_path


# ----------------------------------------------------------------------------------------------- the game's HUD
def _window_cols(e: np.ndarray, win, cols: int) -> np.ndarray:
    """The energy map's columns inside the crop window, resampled to `cols` columns (nearest)."""
    c = e.shape[1]
    x0, x1 = win.x0 * c, (win.x0 + win.w) * c
    idx = np.clip(np.floor(x0 + (np.arange(cols) + 0.5) * (x1 - x0) / cols).astype(int), 0, c - 1)
    return e[:, idx]


def hud_rows(energies: list[np.ndarray], windows: list, panels: list[bool], cfg: dict) -> dict | None:
    """Rows of the source frame the game's top HUD covers (share of the frame height), measured across slots: a HUD
    is drawn by the game at the same place in every gameplay clip, while the board under it changes. Each gameplay
    slot's edge-energy map (measure.py, normalised by its median) is cut to its crop window; a cell is HUD-like when
    its smallest value over the slots is at least `cell_ratio`; a row is a HUD row with at least `min_cells` such
    cells; the HUD runs from the first HUD row within `search_share` of the top to the last one, gaps of up to
    `max_gap_rows` allowed, plus `margin_rows` below. Needs `min_slots` gameplay slots (UI panel slots are left
    out), else None."""
    maps = [e for e, p in zip(energies, panels, strict=True) if not p]
    wins = [w for w, p in zip(windows, panels, strict=True) if not p]
    if len(maps) < cfg["min_slots"]:
        return None
    norm = []
    for e, w in zip(maps, wins, strict=True):
        pos = e[e > 0]
        med = float(np.median(pos)) if pos.size else 0.0
        if med <= 0:
            return None
        norm.append(_window_cols(e / med, w, cfg["cols"]))
    low = np.min(norm, axis=0)
    rows = low.shape[0]
    limit = max(1, int(math.ceil(cfg["search_share"] * rows)))
    hit = [r for r in range(limit) if int(np.sum(low[r] >= cfg["cell_ratio"])) >= cfg["min_cells"]]
    if not hit:
        return None
    last = hit[0]
    for r in hit[1:]:
        if r - last - 1 > cfg["max_gap_rows"]:
            break
        last = r
    end = min(rows, last + 1 + cfg["margin_rows"])  # one map row of margin: the HUD's soft lower edge
    return {"rows": [hit[0], last], "share": [round(hit[0] / rows, 4), round(end / rows, 4)],
            "slots": len(maps), "grid_rows": rows}


def hud_px(hud: dict | None, picture: tuple[int, int], win_y0: float = 0.0, win_h: float = 1.0) -> list[int] | None:
    """Canvas rows [top, bottom] of the HUD in a picture placed at picture = (top, height) showing the window rows
    win_y0 … win_y0 + win_h of the source; None when there is no HUD or it is cropped away."""
    if hud is None:
        return None
    top, h = picture
    a = (hud["share"][0] - win_y0) / win_h
    b = (hud["share"][1] - win_y0) / win_h
    if b <= 0:
        return None
    return [int(top + max(0.0, a) * h), int(math.ceil(top + min(1.0, b) * h))]


def text_zone(canvas: tuple[int, int], safe: dict, hud: list[int] | None, gap_px: int,
              floor_y: int = 0) -> list[int]:
    """Canvas rows a headline may use: from the top safe edge (and under the bar, `floor_y`) or under the HUD plus a
    gap, whichever is lower, to the bottom safe edge (Meta Reels: no key text in the top 14 % and bottom 35 %)."""
    W, H = canvas
    top = max(int(safe["top"] * H), floor_y)
    if hud is not None:
        top = max(top, hud[1] + gap_px)
    return [top, int((1 - safe["bottom"]) * H)]


# ----------------------------------------------------------------------------------------------- designed bands
def _mix(a: tuple, b: tuple, k: float) -> tuple[int, int, int]:
    return tuple(int(round(a[i] * (1 - k) + b[i] * k)) for i in range(3))


def _texture(size: tuple[int, int], tex: dict, color: tuple) -> Image.Image:
    """Fine diagonal lines (brand tone), deterministic."""
    W, H = size
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if not tex or tex.get("alpha", 0) <= 0:
        return img
    d = ImageDraw.Draw(img)
    step, lw = max(4, int(tex["spacing_px"])), max(1, int(tex["width_px"]))
    a = int(255 * tex["alpha"])
    for x in range(-H, W + H, step):
        d.line([(x, H), (x + H, 0)], fill=color[:3] + (a,), width=lw)
    return img


def varied(f: ImageFont.FreeTypeFont, variation: dict | None) -> ImageFont.FreeTypeFont:
    """A variable font set to `variation` ({axis name: value}, e.g. {"Weight": 700}); unnamed axes keep their
    default. A static font with a variation is a settings error."""
    if not variation:
        return f
    try:
        axes = f.get_variation_axes()
    except OSError as e:
        raise ValueError(f"wordmark variation {variation} on a font without variation axes") from e
    names = [a["name"].decode() if isinstance(a["name"], bytes) else a["name"] for a in axes]
    unknown = set(variation) - set(names)
    if unknown:
        raise ValueError(f"wordmark variation axes {sorted(unknown)} not in the font ({names})")
    f.set_variation_by_axes([variation.get(n, a["default"]) for n, a in zip(names, axes, strict=True)])
    return f


def wordmark_sprite(text: str, wm: dict, brand: dict, max_w: int, max_h: int, min_side: int = 0
                    ) -> Image.Image | None:
    """The product name set in the brand font, letter-spaced, fitted into max_w × max_h (cap height), at the
    wordmark's colour and alpha; None when it would be unreadably small."""
    if not text or max_w <= 0 or max_h <= 0:
        return None
    path = str(font_path(wm["font"]))
    size = max_h
    for _ in range(40):
        f = varied(ImageFont.truetype(path, size), wm.get("variation"))
        x0, y0, x1, y1 = f.getbbox(text)
        track = wm.get("tracking", 0.0) * size
        width = sum(f.getlength(ch) for ch in text) + track * (len(text) - 1)
        if width <= max_w and y1 - y0 <= max_h:
            break
        size = max(1, int(size * 0.92))
    # below min_size_share of the short side the name is an unreadable smudge
    if size < max(12, int(wm.get("min_size_share", 0.0) * min_side)):
        return None
    img = Image.new("RGBA", (int(width) + 4, y1 - y0 + 4), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    col = rgba(wm["color"], wm["alpha"], brand)
    x = 2.0
    for ch in text:
        d.text((x, 2 - y0), ch, font=f, fill=col)
        x += f.getlength(ch) + track
    return img


def wordmark_shadow(sprite: Image.Image, sh: dict | None, at: tuple[int, int], canvas: tuple[int, int]
                    ) -> Image.Image | None:
    """A soft black shadow of the wordmark's letters for a canvas-sized layer: the sprite's alpha × `alpha`, blurred
    by `blur_px`, moved down by `offset_px`; None when the design has none."""
    if not sh or sh.get("alpha", 0) <= 0:
        return None
    blur, off = float(sh.get("blur_px", 0)), int(sh.get("offset_px", 0))
    pad = int(math.ceil(3 * blur)) + 1
    mask = Image.new("L", (sprite.width + 2 * pad, sprite.height + 2 * pad), 0)
    mask.paste(sprite.getchannel("A").point(lambda v: int(round(v * sh["alpha"]))), (pad, pad))
    if blur > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(blur))
    layer = Image.new("RGBA", mask.size, (0, 0, 0, 0))
    layer.putalpha(mask)
    out = Image.new("RGBA", canvas, (0, 0, 0, 0))
    out.paste(layer, (at[0] - pad, at[1] - pad + off))
    return out


def frame_overlay(canvas: tuple[int, int], picture: tuple[int, int], design: dict, brand: dict,
                  wordmark: str | None = None, bar_bottom: int = 0) -> Image.Image:
    """The still drawn over the joined video outside the end card: the bands above and below the picture area get a
    brand-tone gradient (over the blurred backdrop, so the game still moves behind it at `alpha_near`, darker
    towards the canvas edge), a fine texture, a soft shadow cast by the picture onto the band and a thin line at the
    picture's edges; `corner_px` > 0 rounds the picture's corners with the band tone (a screen card). Transparent over
    the picture itself. With a `wordmark` design the product name sits small and centred in the top band under the
    progress bar (`bar_bottom`); the bottom band stays empty (the Reels UI covers it)."""
    W, H = canvas
    top, ph = picture
    bot = top + ph
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    base = rgba(design["base_color"], 1.0, brand)
    tint = rgba(design["tint_color"], 1.0, brand)
    tone = _mix(base, tint, design["tint_share"])
    a_near, a_far = design["alpha_near"], design["alpha_far"]

    def band(y0: int, y1: int, near_y: int) -> None:
        if y1 - y0 <= 0:
            return
        col = Image.new("L", (1, y1 - y0), 0)
        px = col.load()
        span = max(1, y1 - y0)
        for k in range(y1 - y0):
            y = y0 + k
            f = min(1.0, abs(near_y - y) / span)
            px[0, k] = int(round(255 * (a_near + (a_far - a_near) * f)))
        layer = Image.new("RGBA", (W, y1 - y0), tone + (0,))
        layer.putalpha(col.resize((W, y1 - y0)))
        tex = _texture((W, y1 - y0), design.get("texture"), rgba(design["texture"]["color"], 1.0, brand)
                       if design.get("texture") else (0, 0, 0, 0))
        layer.alpha_composite(tex)
        out.alpha_composite(layer, (0, y0))

    band(0, top, top)
    band(bot, H, bot)
    sh = design.get("shadow") or {}
    if sh.get("alpha", 0) > 0 and sh.get("px", 0) > 0:  # the picture casts a soft shadow onto both bands
        n = int(sh["px"])
        shade = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(shade)
        for k in range(n):
            a = int(round(255 * sh["alpha"] * (1 - k / n) ** 2))
            if top - 1 - k >= 0:
                d.line([(0, top - 1 - k), (W, top - 1 - k)], fill=(0, 0, 0, a))
            if bot + k < H:
                d.line([(0, bot + k), (W, bot + k)], fill=(0, 0, 0, a))
        out.alpha_composite(shade)
    r = int(design.get("corner_px", 0))
    if r > 0:  # the band tone fills the picture's corners outside a rounded rectangle
        m = Image.new("L", (W, ph), 255)
        ImageDraw.Draw(m).rounded_rectangle((0, 0, W - 1, ph - 1), radius=r, fill=0)
        corner = Image.new("RGBA", (W, ph), tone + (255,))
        corner.putalpha(m)
        out.alpha_composite(corner, (0, top))
    ln = design.get("line") or {}
    if ln.get("px", 0) > 0 and ln.get("alpha", 0) > 0:
        lw = int(ln["px"])
        col = rgba(ln["color"], ln["alpha"], brand)
        d = ImageDraw.Draw(out)
        if r > 0:  # the line hugs the rounded picture from outside: it lies in the band, not on the picture's edge
            d.rounded_rectangle((-lw, top - lw, W - 1 + lw, bot - 1 + lw), radius=r + lw, outline=col, width=lw)
        else:
            d.rectangle((0, top - lw, W, top - 1), fill=col)
            d.rectangle((0, bot, W, bot + lw - 1), fill=col)
    wm = design.get("wordmark") or {}
    if wordmark and wm.get("enabled") and "top" in wm.get("bands", []):
        gap = int(wm["below_bar_gap_share"] * max(1, top - bar_bottom)) if bar_bottom else 0
        y0, y1 = bar_bottom + gap, top - int((design.get("shadow") or {}).get("px", 0))
        sp = wordmark_sprite(wordmark, wm, brand, int(wm["max_width_share"] * W),
                             min(int(wm["max_band_share"] * top), max(0, y1 - y0)), min(W, H))
        if sp is not None:
            at = ((W - sp.width) // 2, max(0, (y0 + y1 - sp.height) // 2))
            shade = wordmark_shadow(sp, wm.get("shadow"), at, (W, H))  # the shadow lifts the gold wordmark off the band
            if shade is not None:
                out.alpha_composite(shade)
            out.alpha_composite(sp, at)
    return out
