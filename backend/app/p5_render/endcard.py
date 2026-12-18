"""Modular end card from end_cards.json (spec: F3x design §14).

Components are drawn as sprites and placed by a layout template into regions of the channel safe rectangle, over a
background still, with a staggered entry animation written as an image sequence. Pure apart from writing files;
`compose` (the geometry) is a pure function for the tests.

Components: media (product frame card), brand_mark (logo, else the product name as a wordmark), product_name,
tagline, cta, platforms (plain text chips, no store badges), brand_line.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from app.core.rules import Settings, load_settings
from app.p5_render.anim import SeqLayer, ease_out_back, ease_out_cubic, frames_of, write_sequence
from app.p5_render.overlays import (
    apply_case,
    cover,
    draw_text,
    fit_lines,
    font,
    has_glyphs,
    linear_gradient,
    place,
    radial_glow,
    rgba,
    rounded_mask,
    soft_shadow,
    text_len,
    with_shadow,
)

Rect = tuple[float, float, float, float]


# ----------------------------------------------------------------------------------------------- geometry (pure)
def safe_rect(canvas: tuple[int, int], safe: dict) -> Rect:
    W, H = canvas
    return safe["side"] * W, safe["top"] * H, (1 - safe["side"]) * W, (1 - safe["bottom"]) * H


def region_px(region: list[float], rect: Rect) -> Rect:
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    return x0 + region[0] * w, y0 + region[1] * h, x0 + region[2] * w, y0 + region[3] * h


def orientation(canvas: tuple[int, int]) -> str:
    return "landscape" if canvas[0] > canvas[1] else "portrait"


def layout_of(entry: dict, canvas: tuple[int, int]) -> dict:
    """A layout's regions for the canvas: its square layout on 1:1 when it has one, else by orientation."""
    if canvas[0] == canvas[1] and entry.get("square"):
        return entry["square"]
    return entry[orientation(canvas)]


def compose(sizes: dict[str, tuple[int, int]], layout: dict, rect: Rect, gap: int
            ) -> tuple[dict[str, tuple[int, int, int, int]], float]:
    """Boxes (x0, y0, x1, y1) of the components in their groups and the worst overflow ratio (≤ 1 = everything fits).
    Groups stack their items vertically in the configured order with `gap` between them."""
    boxes: dict[str, tuple[int, int, int, int]] = {}
    worst = 0.0
    if "media" in sizes and layout.get("media_box"):
        mx0, my0, mx1, my1 = region_px(layout["media_box"], rect)
        w, h = sizes["media"]
        x = mx0 + (mx1 - mx0 - w) / 2
        y = my0 + (my1 - my0 - h) / 2
        boxes["media"] = (int(x), int(y), int(x + w), int(y + h))
    for g in layout["groups"]:
        items = [n for n in g["items"] if n in sizes]
        if not items:
            continue
        rx0, ry0, rx1, ry1 = region_px(g["region"], rect)
        rh = ry1 - ry0
        total = sum(sizes[n][1] for n in items) + gap * (len(items) - 1)
        worst = max(worst, total / max(1.0, rh), max(sizes[n][0] for n in items) / max(1.0, rx1 - rx0))
        if g["valign"] == "top":
            y = ry0
        elif g["valign"] == "bottom":
            y = ry1 - total
        else:
            y = ry0 + (rh - total) / 2 + g.get("y_bias", 0.0) * rh
        y = max(ry0, min(y, ry1 - total)) if total <= rh else ry0
        for n in items:
            w, h = sizes[n]
            if g["align"] == "left":
                x = rx0
            elif g["align"] == "right":
                x = rx1 - w
            else:
                x = rx0 + (rx1 - rx0 - w) / 2
            boxes[n] = (int(x), int(y), int(x + w), int(y + h))
            y += h + gap
    return boxes, worst


def item_widths(layout: dict, rect: Rect) -> dict[str, int]:
    out = {}
    for g in layout["groups"]:
        x0, _, x1, _ = region_px(g["region"], rect)
        for n in g["items"]:
            out[n] = int(x1 - x0)
    if layout.get("media_box"):
        x0, y0, x1, y1 = region_px(layout["media_box"], rect)
        out["media"] = int(x1 - x0)
    return out


# ----------------------------------------------------------------------------------------------- components
def _tight(img: Image.Image) -> Image.Image:
    b = img.getchannel("A").getbbox()
    return img.crop(b) if b else img


def text_sprite(lines: list[str], f, color: tuple, align: str, spacing: float, tracking: float = 0.0,
                shadow: dict | None = None, stroke: int = 0, stroke_fill: tuple = (0, 0, 0, 255)) -> Image.Image:
    asc, desc = f.getmetrics()
    lh = int(round((asc + desc) * spacing))
    widths = [text_len(f, ln, tracking) for ln in lines]
    m = int(0.4 * f.size) + stroke
    W = int(max(widths)) + 2 * m
    H = lh * (len(lines) - 1) + asc + desc + 2 * m
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for k, (ln, w) in enumerate(zip(lines, widths, strict=True)):
        x = m if align == "left" else m + (max(widths) - w) / 2
        draw_text(d, (x, m + k * lh), ln, f, color, tracking, stroke, stroke_fill)
    return _tight(with_shadow(img, shadow, f.size))


def button_sprite(text: str, cfg: dict, style: dict, fill: tuple, text_color: tuple, size: int,
                  max_w: int, lang: str | None = None, keep: list[str] | None = None) -> Image.Image:
    """The CTA. Shapes (end_cards cta_styles): pill, rounded, rect (filled or outlined) and underline (the text in
    the accent colour over an accent bar, no box). `full_width` stretches a button to its column."""
    cfg = {**cfg, **{k: style[k] for k in ("pad_x_share", "pad_y_share", "min_pad_x_share", "outline_share",
                                           "chevron", "font") if k in style}}
    t = apply_case(text, cfg["case"], lang, keep)
    shape = style["shape"]
    while True:
        f = font(cfg["font"], size)
        cap = f.getbbox("H", anchor="la")
        chev = int(0.5 * (cap[3] - cap[1])) if cfg.get("chevron") else 0
        px, py = int(cfg["pad_x_share"] * size), int(cfg["pad_y_share"] * size)
        tw = int(f.getlength(t)) + (chev + int(0.45 * size) if chev else 0)
        if tw + 2 * px > max_w and cfg.get("min_pad_x_share") is not None:
            # a long CTA gives up side padding before it gives up size (e.g. "TRY THE DEMO ON STEAM")
            px = max(int(cfg["min_pad_x_share"] * size), (max_w - tw) // 2)
        if tw + 2 * px <= max_w or size <= 12:
            break
        size = int(size * 0.94)
    bh = (cap[3] - cap[1]) + 2 * py
    bw = tw + 2 * px
    m = int(0.5 * py) + 6
    if style.get("full_width"):
        bw = max(bw, max_w - 2 * m)
    img = Image.new("RGBA", (bw + 2 * m, bh + 2 * m + m), (0, 0, 0, 0))
    lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    box = (m, m, m + bw, m + bh)
    r = {"pill": bh // 2, "underline": 0}.get(shape, int(style.get("radius_share", 0.18) * bh))
    tc = text_color
    if shape == "underline":
        tc = fill
        bar = max(3, int(style.get("bar_share", 0.08) * size))
        yb = m + py + (cap[3] - cap[1]) + int(style.get("bar_gap_share", 0.24) * size)
        d.rectangle((m + px, yb, m + px + tw, yb + bar), fill=fill)
    elif style["filled"]:
        d.rounded_rectangle(box, radius=r, fill=fill)
        img.alpha_composite(soft_shadow(lay, cfg["shadow_alpha"], 0, max(2, py // 3), max(2, py // 2)))
    else:
        d.rounded_rectangle(box, radius=r, outline=fill, width=max(2, int(cfg["outline_share"] * size)))
        tc = fill
    img.alpha_composite(lay)
    d = ImageDraw.Draw(img)
    tx = m + (bw - tw) // 2 if style.get("full_width") else m + px
    ty = m + py - cap[1]
    d.text((tx, ty), t, font=f, anchor="la", fill=tc)
    if chev:
        cx = tx + int(f.getlength(t)) + int(0.45 * size)
        cy = m + py + (cap[3] - cap[1]) / 2
        lw = max(3, int(0.11 * size))
        d.line([(cx, cy - chev / 2), (cx + chev / 2, cy), (cx, cy + chev / 2)], fill=tc, width=lw, joint="curve")
    out = _tight(img)
    out.info["font_px"] = f.size  # QA EC-1 reads the CTA size (R8)
    return out


def chips_sprite(labels: list[str], cfg: dict, color: tuple, size: int, max_w: int,
                 fill: tuple | None = None, min_size: int = 10, mark: tuple | None = None,
                 mark_check: tuple | None = None) -> Image.Image:
    """Text chips; too wide, the font shrinks down to `min_size` (the readable floor), then the chips wrap into rows.

    Modes: chips (outlined pills in a row), tiles (one full-width tile per label with a drawn check mark: the offer
    stack) and inline (plain text joined by " · "). The chosen font size is kept in the sprite's info["font_px"] (R8).
    """
    mode = cfg.get("mode", "chips")
    size = max(size, min_size)
    if mode == "inline":
        return _inline_sprite(labels, cfg, color, size, max_w, min_size)
    while True:
        f = font(cfg["font"], size)
        px, py = int(cfg["pad_x_share"] * size), int(cfg["pad_y_share"] * size)
        gap = int(cfg["gap_share"] * size)
        cap = f.getbbox("H", anchor="la")
        ch = (cap[3] - cap[1]) + 2 * py
        if mode == "tiles":
            mk = int(cfg.get("mark_share", 1.0) * (cap[3] - cap[1]))
            ws = [int(f.getlength(lb)) + 2 * px + mk + px for lb in labels]
            total = max(ws)
        else:
            ws = [int(f.getlength(lb)) + 2 * px for lb in labels]
            total = sum(ws) + gap * (len(ws) - 1)
        if total <= max_w or size <= min_size:
            break
        size = max(min_size, int(size * 0.92))
    lw = max(2, int(cfg["outline_share"] * size))
    if mode == "tiles":
        tw = max(max(ws), int(cfg.get("width_share", 1.0) * max_w) - 2 * lw)
        img = Image.new("RGBA", (tw + 2 * lw, len(labels) * ch + (len(labels) - 1) * gap + 2 * lw), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        r = int(cfg.get("radius_share", 0.22) * ch)
        for k, lb in enumerate(labels):
            y = lw + k * (ch + gap)
            d.rounded_rectangle((lw, y, lw + tw, y + ch), radius=r, fill=fill,
                                outline=color if cfg.get("tile_outline") else None, width=lw)
            cx, cy = lw + px + mk / 2, y + ch / 2
            d.ellipse((cx - mk / 2, cy - mk / 2, cx + mk / 2, cy + mk / 2), fill=mark or color)
            w = max(2, int(0.14 * mk))  # a drawn check (no emoji, no glyph)
            tick = [(cx - 0.26 * mk, cy + 0.02 * mk), (cx - 0.06 * mk, cy + 0.22 * mk), (cx + 0.28 * mk, cy - 0.2 * mk)]
            d.line(tick, fill=mark_check or (255, 255, 255, 255), width=w, joint="curve")
            d.text((lw + 2 * px + mk, y + py - cap[1]), lb, font=f, anchor="la", fill=color)
        img.info.update(font_px=size, rows=len(labels))
        return img
    rows: list[list[int]] = [[]]
    for i, w in enumerate(ws):  # rows that fit max_w (a single chip wider than it keeps its own row)
        used = sum(ws[j] for j in rows[-1]) + gap * len(rows[-1])
        if rows[-1] and used + w > max_w:
            rows.append([])
        rows[-1].append(i)
    row_w = [sum(ws[i] for i in r) + gap * (len(r) - 1) for r in rows]
    img = Image.new("RGBA", (max(row_w) + 2 * lw, len(rows) * ch + (len(rows) - 1) * gap + 2 * lw), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for k, r in enumerate(rows):
        x = lw + (max(row_w) - row_w[k]) // 2
        y = lw + k * (ch + gap)
        for i in r:
            d.rounded_rectangle((x, y, x + ws[i], y + ch), radius=ch // 2, outline=color, width=lw, fill=fill)
            d.text((x + px, y + py - cap[1]), labels[i], font=f, anchor="la", fill=color)
            x += ws[i] + gap
    img.info.update(font_px=size, rows=len(rows))
    return img


def _inline_sprite(labels: list[str], cfg: dict, color: tuple, size: int, max_w: int, min_size: int) -> Image.Image:
    """Labels as one line of plain text (" · "), shrinking to the floor; still too wide, one label per line."""
    tr = cfg.get("tracking", 0.0)
    joined = cfg.get("joiner", " · ").join(labels)
    while True:
        f = font(cfg["font"], size)
        if text_len(f, joined, tr) <= max_w or size <= min_size:
            break
        size = max(min_size, int(size * 0.92))
    lines = [joined] if text_len(f, joined, tr) <= max_w else labels
    img = text_sprite(lines, f, color, cfg.get("align", "center"), cfg.get("line_spacing", 1.25), tr)
    img.info.update(font_px=f.size, rows=len(lines))
    return img


def glow_sprite(cta: Image.Image, cfg: dict, color: tuple, unit: int) -> Image.Image:
    """Soft glow of the CTA button: a blurred rounded shape `spread_share` larger than the button (full alpha; the
    animation sets its opacity)."""
    pad = int(cfg["spread_share"] * cta.height) + int(3 * cfg["blur_share"] * unit)
    w, h = cta.width + 2 * pad, cta.height + 2 * pad
    shape = Image.new("RGBA", (w, h), color[:3] + (0,))
    m = Image.new("L", (w, h), 0)
    inset = int(3 * cfg["blur_share"] * unit)
    ImageDraw.Draw(m).rounded_rectangle((inset, inset, w - inset, h - inset), radius=(h - 2 * inset) // 2, fill=255)
    shape.putalpha(m.filter(ImageFilter.GaussianBlur(cfg["blur_share"] * unit)))
    return shape


def media_sprite(frame: Image.Image, box_wh: tuple[int, int], cfg: dict, brand: dict, unit: int,
                 anchor: float = 0.5) -> Image.Image:
    w, h = box_wh
    pic = cover(frame.convert("RGBA"), w, h, anchor)
    r = int(cfg["radius_share"] * unit)
    pic.putalpha(rounded_mask((w, h), r))
    bw = max(2, int(cfg["border_share"] * unit))
    m = bw + int(0.04 * unit)
    img = Image.new("RGBA", (w + 2 * m, h + 2 * m), (0, 0, 0, 0))
    shape = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(shape).rounded_rectangle((m - bw, m - bw, m + w + bw, m + h + bw), radius=r + bw,
                                            fill=rgba(cfg["border_color"], 1.0, brand))
    img.alpha_composite(soft_shadow(shape, cfg["shadow_alpha"], 0, int(0.012 * unit), int(0.025 * unit)))
    img.alpha_composite(shape)
    img.alpha_composite(pic, (m, m))
    return img


ADDRESS = re.compile(r"^(https?://)?(www\.)?[\w-]+(\.[\w-]+)+(/\S*)?$")


def is_address(text: str) -> bool:
    """A web address (example.co, www.shop.com/x): where to buy, not a store or device name."""
    return bool(ADDRESS.match(text.strip()))


def first_statements(text: str | None, n: int) -> tuple[str | None, bool]:
    """The first `n` sentences of a tagline (a sentence ends at . ! ? or … followed by a space); True if cut."""
    if not text:
        return text, False
    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    if len(parts) <= n:
        return text, False
    return " ".join(parts[:n]), True


@dataclass
class Copy:
    product: str
    brand: str | None
    cta: str | None
    tagline: str | None
    platforms: list[str]
    offers: list[str] = field(default_factory=list)  # offer chips from the verified project facts
    short: str | None = None  # the name shown when the product name would take short_name_lines lines


def component_cfg(end: dict, ccfg: dict) -> dict:
    """The components' settings with the design's `type` overrides merged in (face, colour, tracking, stroke, chip
    mode)."""
    t = end.get("type") or {}
    return {**ccfg, **{k: {**ccfg[k], **v} for k, v in t.items() if k in ccfg and isinstance(ccfg[k], dict)}}


def face_for(c: dict, base: dict, text: str | None) -> tuple[str, str | None]:
    """The design's face for `text`, or the component's base face when the design's face cannot draw a character
    (e.g. Turkish İ ı ş ğ in a display face). Returns (face, the face given up or None)."""
    if text and c["font"] != base["font"] and not has_glyphs(c["font"], text):
        return base["font"], c["font"]
    return c["font"], None


def platform_label(end: dict, cfg: dict, platforms: list[str]) -> list[str]:
    """Platform row: one line "Available on STEAM · PC · MAC" (the language's prefix; none for an address)."""
    shown = [p if cfg.get("address_case") == "as_written" and is_address(p)
             else apply_case(p, cfg.get("case"), end.get("lang")) for p in platforms]
    if cfg.get("mode") != "row":
        return shown
    pre = (cfg.get("prefix") or {}).get(end.get("lang") or "")
    line = cfg.get("joiner", " · ").join(shown)
    if pre and not any(is_address(p) for p in platforms):
        line = f"{apply_case(pre, cfg.get('case'), end.get('lang'))}  {line}"
    return [line]


def build_sprites(end: dict, ccfg: dict, styles: dict, brand: dict, canvas: tuple[int, int], widths: dict[str, int],
                  copy: Copy, logo: Path | None, media: Image.Image | None, media_wh: tuple[int, int] | None,
                  align: dict[str, str], scale: float, media_anchor: float = 0.5) -> dict[str, Image.Image]:
    W, H = canvas
    unit = min(W, H)
    on = end["components"]
    base = ccfg
    ccfg = component_cfg(end, ccfg)
    cols = end.get("colors") or {}
    tcol = cols.get("text")
    shadows = cols.get("shadow", True)
    out: dict[str, Image.Image] = {}
    fallback: dict[str, str] = {}
    has_logo = logo is not None and logo.is_file()
    isc = end.get("item_scale") or {}  # PQ-10: a variant may enlarge single components (big name, big CTA)

    def sz(name: str, share: float) -> int:
        return int(share * unit * scale * isc.get(name, 1.0))

    def chars(name: str) -> int:  # a variant may set the line length of a component (bold type)
        return int((end.get("line_chars") or {}).get(name) or ccfg[name]["max_line_chars"])

    def words(name: str, text: str, px: int, width: int):
        c = ccfg[name]
        fname, lost = face_for(c, base[name], text)
        if lost:
            fallback[name] = f"{lost} lacks a character of the text: {fname}"
        txt = apply_case(text, c["case"], end.get("lang"), end.get("keep_case")) if c.get("case") else text
        return fit_lines(txt, fname, px, chars(name), width, c.get("tracking", 0.0))

    def stroke_of(c: dict, f) -> tuple[int, tuple]:
        return (int(c.get("stroke_share", 0.0) * f.size), rgba(c.get("stroke_color", "#000000"), 1.0, brand))
    chip_fill = cols.get("chip_fill")
    chip_text = cols.get("chip_text")
    if on.get("media") and media is not None and media_wh:
        out["media"] = media_sprite(media, media_wh, ccfg["media"], brand, unit, media_anchor)
    if on.get("brand_mark"):
        c = ccfg["brand_mark"]
        if has_logo:
            lg = Image.open(logo).convert("RGBA")
            lw = int(min(widths.get("brand_mark", W), sz("brand_mark", c["logo_width_share"])))
            lh = max(1, int(lg.height * lw / lg.width))
            cap = sz("brand_mark", c["logo_max_height_share"])
            if lh > cap:
                lw, lh = max(1, int(lw * cap / lh)), cap
            out["brand_mark"] = with_shadow(_pad(lg.resize((lw, lh), Image.LANCZOS), int(0.03 * unit)),
                                            c["shadow"], int(c["size_share"] * unit))
        else:  # the name as a wordmark, capped at max_text_share; a long name gives way to the short one
            px = min(sz("brand_mark", c["size_share"]), int(c.get("max_text_share", 1.0) * unit))
            name, why = copy.product, None
            lines, f = words("brand_mark", name, px, widths.get("brand_mark", W))
            if c.get("short_name_lines") and len(lines) >= c["short_name_lines"] and copy.short \
                    and copy.short.strip() != name.strip():
                why = f"the product name takes {len(lines)} lines (>= {c['short_name_lines']}): the short name"
                name = copy.short
                lines, f = words("brand_mark", name, px, widths.get("brand_mark", W))
            sw, sf = stroke_of(c, f)
            out["brand_mark"] = text_sprite(lines, f, rgba(tcol or c["color"], 1.0, brand),
                                            align.get("brand_mark", "center"), c.get("line_spacing", 1.0),
                                            c.get("tracking", 0.0), c["shadow"] if shadows else None, sw, sf)
            out["brand_mark"].info.update(name_shown=name, font_px=f.size, lines=len(lines), why=why)
    if on.get("product_name") and has_logo:
        c = ccfg["product_name"]
        lines, f = fit_lines(copy.product, c["font"], sz("product_name", c["size_share"]), c["max_line_chars"],
                             widths.get("product_name", W))
        out["product_name"] = text_sprite(lines, f, rgba(tcol or c["color"], 1.0, brand),
                                          align.get("product_name", "center"), 1.0, 0.0,
                                          c["shadow"] if shadows else None)
    if on.get("tagline") and copy.tagline:
        c = ccfg["tagline"]
        lines, f = words("tagline", copy.tagline, sz("tagline", c["size_share"]), widths.get("tagline", W))
        sw, sf = stroke_of(c, f)
        out["tagline"] = text_sprite(lines, f, rgba(tcol or c["color"], c["alpha"], brand),
                                     align.get("tagline", "center"), c["line_spacing"], c.get("tracking", 0.0),
                                     c["shadow"] if shadows else None, sw, sf)
        out["tagline"].info.update(font_px=f.size, lines=len(lines))
    if on.get("cta") and copy.cta:
        c = dict(ccfg["cta"])
        c["font"], lost = face_for(c, base["cta"], copy.cta)
        if lost:
            fallback["cta"] = f"{lost} lacks a character of the text: {c['font']}"
        st = styles[end["cta_style"]]
        out["cta"] = button_sprite(copy.cta, c, st, rgba(cols.get("cta_fill") or c["fill"], 1.0, brand),
                                   rgba(cols.get("cta_text") or c["text_color"], 1.0, brand),
                                   sz("cta", c["size_share"]), widths.get("cta", W), end.get("lang"),
                                   end.get("keep_case"))
        glow = (end.get("cta_loop") or {}).get("glow")
        if glow:  # PQ-10: a soft brand-colour glow behind the button, pulsing with it
            out["cta_glow"] = glow_sprite(out["cta"], glow, rgba(cols.get("cta_fill") or c["fill"], 1.0, brand), unit)
    for name, labels in (("offer", copy.offers if on.get("offer") else []),
                         ("platforms", copy.platforms if on.get("platforms") else [])):
        if not labels:  # the offer the voice just spoke, as chips; platforms as chips or a row
            continue
        c = dict(ccfg[name])
        shown = platform_label(end, c, labels) if name == "platforms" else labels
        c["font"], lost = face_for(c, base[name], " ".join(shown))
        if lost:
            fallback[name] = f"{lost} lacks a character of the text: {c['font']}"
        if c.get("mode") == "row":
            c = {**c, "mode": "inline"}
        fa = cols.get("chip_fill_alpha", c["fill_alpha"])
        out[name] = chips_sprite(shown, c, rgba(chip_text or tcol or c["color"], c.get("alpha", 1.0), brand),
                                 sz(name, c["size_share"]), widths.get(name, W),
                                 rgba(chip_fill or c["fill"], fa, brand) if fa else None,
                                 int(c.get("min_text_share", 0.0) * unit),
                                 rgba(c["mark_color"], 1.0, brand) if c.get("mark_color") else None,
                                 rgba(c["mark_check"], 1.0, brand) if c.get("mark_check") else None)
        out[name].info["shown"] = shown
    if (on.get("brand_line") and copy.brand and copy.brand.strip().lower() != copy.product.strip().lower()):
        c = ccfg["brand_line"]
        f = font(c["font"], int(c["size_share"] * unit * scale))
        out["brand_line"] = text_sprite([apply_case(copy.brand, c["case"], end.get("lang"), end.get("keep_case"))], f,
                                        rgba(tcol or c["color"], c["alpha"], brand), "center", 1.0, c["tracking"])
    for k, why in fallback.items():  # the report says which face was given up (R8)
        if k in out:
            out[k].info["font_fallback"] = why
    return out


def _pad(img: Image.Image, m: int) -> Image.Image:
    out = Image.new("RGBA", (img.width + 2 * m, img.height + 2 * m), (0, 0, 0, 0))
    out.alpha_composite(img, (m, m))
    return out


# ----------------------------------------------------------------------------------------------- background
def group_scrim(canvas: tuple[int, int], top: float, color: tuple, feather: float) -> Image.Image:
    """Dark scrim that starts `feather` px above the first component and is full from there down (lower thirds)."""
    W, H = canvas
    col = Image.new("L", (1, H), 0)
    px = col.load()
    for y in range(H):
        v = (y - (top - feather)) / max(1.0, feather)
        px[0, y] = int(color[3] * (0.0 if v <= 0 else 1.0 if v >= 1 else v * v * (3 - 2 * v)))
    img = Image.new("RGBA", (W, H), color[:3] + (0,))
    img.putalpha(col.resize((W, H)))
    return img


def frame_layer(ly: dict, canvas: tuple[int, int], brand: dict, frame: Image.Image, boxes: dict,
                anchor: float = 0.5) -> tuple[Image.Image, tuple[int, int]] | None:
    """The closing frame, crisp, filling the area above the copy (or left of it on 16:9): full-bleed or an
    inset rounded panel, an optional hard diagonal edge and a brand strip along that edge. (image, position)."""
    W, H = canvas
    unit = min(W, H)
    ori = "square" if W == H and "square" in ly["edge"] else orientation(canvas)
    side = ly["edge"][ori]
    copy_boxes = [b for k, b in boxes.items() if k not in ("media", "cta_glow")]
    if not copy_boxes:
        return None
    pad = ly.get("pad_share", 0.02) * unit
    ins = ly.get("inset_share", 0.0) * unit
    if side == "top":
        x0, y0, x1, y1 = ins, ly.get("top_share", 0.0) * H + ins, W - ins, min(b[1] for b in copy_boxes) - pad
    else:
        x0, y0, x1, y1 = ins, ins, min(b[0] for b in copy_boxes) - pad, H - ins
    w, h = int(x1 - x0), int(y1 - y0)
    if w < 0.2 * unit or h < 0.2 * unit:
        return None
    pic = cover(frame.convert("RGB"), w, h, anchor if side == "top" else 0.5).convert("RGBA")
    if ly.get("darken", 1.0) < 1.0:
        pic = Image.eval(pic.convert("RGB"), lambda v, k=ly["darken"]: int(v * k)).convert("RGBA")
    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    diag = int(ly.get("diagonal_share", 0.0) * (H if side == "top" else W))
    poly = ([(0, 0), (w, 0), (w, h - diag), (0, h)] if side == "top" else [(0, 0), (w, 0), (w - diag, h), (0, h)])
    d.polygon(poly, fill=255)
    if ly.get("radius_share"):
        r = int(ly["radius_share"] * unit)
        mask = ImageChops.darker(mask, rounded_mask((w, h), r).convert("L"))
    pic.putalpha(mask)
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    e = ly.get("edge_line")
    if e:  # a brand strip along the cut (diagonal) or around the panel
        lw = max(2, int(e["share"] * unit))
        col = rgba(e["color"], 1.0, brand)
        if ly.get("radius_share"):
            ImageDraw.Draw(pic).rounded_rectangle((0, 0, w - 1, h - 1), radius=int(ly["radius_share"] * unit),
                                                  outline=col, width=lw)
        else:
            a, b = (poly[3], poly[2]) if side == "top" else (poly[1], poly[2])
            out.alpha_composite(pic)
            ImageDraw.Draw(out).line([a, b], fill=col, width=lw)
            return out, (int(x0), int(y0))
    out.alpha_composite(pic)
    return out, (int(x0), int(y0))


def vignette(canvas: tuple[int, int], color: tuple, inner: float, power: float) -> Image.Image:
    """Key art: dark edges, clear middle (alpha rises from `inner` of the half-diagonal outwards)."""
    W, H = canvas
    sw, sh = max(2, W // 8), max(2, H // 8)
    m = Image.new("L", (sw, sh), 0)
    px = m.load()
    for y in range(sh):
        for x in range(sw):
            dx, dy = (x + 0.5) / sw * 2 - 1, (y + 0.5) / sh * 2 - 1
            r = math.sqrt(dx * dx + dy * dy) / math.sqrt(2)
            v = max(0.0, min(1.0, (r - inner) / max(1e-3, 1 - inner)))
            px[x, y] = int(color[3] * v ** power)
    img = Image.new("RGBA", (W, H), color[:3] + (0,))
    img.putalpha(m.resize((W, H), Image.BICUBIC))
    return img


def background_still(bg: dict, canvas: tuple[int, int], brand: dict, image: Image.Image | None,
                     boxes: dict | None = None, frame: Image.Image | None = None,
                     anchor: float = 0.5) -> Image.Image | None:
    """The still drawn over the closing picture (which FFmpeg blurs, freezes or keeps): solid fills, gradients,
    glows, a scrim behind the components, an optional brand image, the crisp closing frame and a
    vignette."""
    layers = bg.get("layers") or []
    if not layers:
        return None
    W, H = canvas
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for ly in layers:
        t = ly["type"]
        if t == "solid":
            out.alpha_composite(Image.new("RGBA", (W, H), rgba(ly["color"], ly["alpha"], brand)))
        elif t == "linear":
            out.alpha_composite(linear_gradient((W, H), rgba(ly["from"], ly["from_alpha"], brand),
                                                rgba(ly["to"], ly["to_alpha"], brand), ly["angle"],
                                                ly.get("start", 0.0)))
        elif t == "radial":
            out.alpha_composite(radial_glow((W, H), rgba(ly["color"], ly["alpha"], brand), tuple(ly["center"]),
                                            ly["radius_share"]))
        elif t == "group_scrim" and boxes:
            top = min(b[1] for k, b in boxes.items() if k != "media") - ly.get("pad_share", 0.0) * H
            out.alpha_composite(group_scrim((W, H), top, rgba(ly["color"], ly["alpha"], brand),
                                            ly["feather_share"] * H))
            if ly.get("edge"):  # a brand-colour strip on the panel's top edge
                eh = max(2, int(ly["edge"]["share"] * H))
                y0 = max(0, int(top - ly["feather_share"] * H))
                out.alpha_composite(Image.new("RGBA", (W, eh), rgba(ly["edge"]["color"], 1.0, brand)), (0, y0))
        elif t == "frame" and frame is not None and boxes:
            got = frame_layer(ly, (W, H), brand, frame, boxes, anchor)
            if got is not None:
                out.alpha_composite(got[0], got[1])
        elif t == "vignette":
            out.alpha_composite(vignette((W, H), rgba(ly["color"], ly["alpha"], brand), ly["inner"], ly["power"]))
        elif t == "image" and image is not None:
            pic = cover(image.convert("RGB"), W, H).filter(ImageFilter.GaussianBlur(ly["blur_share"] * min(W, H)))
            pic = Image.eval(pic, lambda v, k=ly["darken"]: int(v * k)).convert("RGBA")
            out.alpha_composite(pic)
    return out


# ----------------------------------------------------------------------------------------------- animation
def _r(x: float) -> float:
    return round(x, 3)


def stagger(names: list[str], anim: dict, sec: float) -> tuple[float, float, float]:
    """(start, item delay, item duration) of the staggered entry, compressed so every item settles before 60% of
    the card."""
    start, delay, dur = anim["start"], anim["item_delay"], anim["item_sec"]
    end_all = start + max(0, len(names) - 1) * delay + dur
    limit = 0.6 * sec
    if end_all > limit:
        k = limit / end_all
        start, delay, dur = start * k, delay * k, dur * k
    return start + float(anim.get("shift", 0.0)), delay, dur  # shift: the CTA's beat delay (cta_on_beat)


def cta_appear_sec(names: list[str], anim: dict, sec: float) -> float | None:
    """Seconds into the card at which the CTA button starts to appear (PQ-11: the SFX layer's CTA hit)."""
    staged = [nm for nm in names if nm != "cta_glow"]
    if "cta" not in staged:
        return None
    start, delay, _ = stagger(names, anim, sec)
    return round(start + staged.index("cta") * delay, 3)


def cta_on_beat(t: float, points: list[tuple[float, str]], cfg: dict) -> dict | None:
    """Delay the card's entry so the CTA button appears on the next music downbeat or accent (end_cards cta_beat).

    At most max_delay_sec later and never earlier; the card's start and the closing slot stay. `t` and `points`
    [(time, kind)] are seconds into the card. Returns {from, to, shift, kind}, or None when nothing is in range."""
    if not cfg.get("enabled") or not points:
        return None
    tol = 0.5 / 60  # half a frame at 60 fps: a point this close counts as "now"
    ahead = sorted((pt, k) for pt, k in points if t - tol <= pt <= t + cfg["max_delay_sec"])
    if not ahead:
        return None
    pt, kind = ahead[0]
    shift = round(max(0.0, pt - t), 3)
    return {"from": round(t, 3), "to": round(t + shift, 3), "shift": shift, "kind": kind}


def item_states(names: list[str], anim: dict, sec: float, fps: int, canvas: tuple[int, int]
                ) -> list[tuple[tuple, int]]:
    """Per-frame state: one (alpha, dx, dy, scale) per item, staggered; every item settles before 60% of the card
    and the CTA gets one pulse afterwards when there is time."""
    W, H = canvas
    total = max(1, frames_of(sec, fps))
    start, delay, dur = stagger(names, anim, sec)
    pulse = anim.get("pulse")
    loop = anim.get("loop")
    staged = [nm for nm in names if nm != "cta_glow"]  # the glow follows the CTA's own stagger slot
    k_cta = staged.index("cta") if "cta" in staged else 0
    loop_t0 = start + k_cta * delay + dur  # the CTA has landed
    runs: list[tuple[tuple, int]] = []
    for fr in range(total):
        t = fr / fps
        row = []
        for nm in names:
            j = k_cta if nm == "cta_glow" else staged.index(nm)
            p = (t - start - j * delay) / max(dur, 1e-3)
            e = ease_out_cubic(p)
            a, dx, dy, s = e, 0, 0, 1.0
            if anim["type"] == "rise":
                dy = int(round(anim["rise_share"] * H * (1 - e)))
            elif anim["type"] == "pop":
                a = min(1.0, max(0.0, p) * 3)
                s = anim["pop_from"] + (1 - anim["pop_from"]) * ease_out_back(p, anim["overshoot"]) if p > 0 else 0.0
            elif anim["type"] == "slide":
                dx = -int(round(anim["slide_share"] * W * (1 - e)))
            in_pulse = pulse and pulse["at"] + pulse["sec"] <= sec and pulse["at"] <= t <= pulse["at"] + pulse["sec"]
            if nm in ("cta", "cta_glow") and loop and t >= loop_t0:  # PQ-10: the CTA keeps breathing
                ph = math.sin(math.pi * loop["hz"] * (t - loop_t0)) ** 2
                s *= 1 + (loop["scale"] - 1) * ph
                if nm == "cta_glow":
                    lo, hi = loop["glow"]["alpha"]
                    a = min(a, lo + (hi - lo) * ph)
            elif nm == "cta_glow":
                a = 0.0
            elif nm == "cta" and in_pulse:
                s *= 1 + (pulse["scale"] - 1) * math.sin(math.pi * (t - pulse["at"]) / pulse["sec"])
            row.append((_r(a), dx, dy, _r(s)))
        runs.append((tuple(row), 1))
    return runs


# ----------------------------------------------------------------------------------------------- render
@dataclass
class EndCardRender:
    seq: SeqLayer
    bg_png: Path | None
    mode: str  # blur | freeze | keep | reward (what FFmpeg does with the closing picture)
    darken: float
    bg_sec: float
    info: dict
    reward: dict | None = None  # PQ-10: zoom, light blur and flash of the frozen reward frame


def layout_card(end: dict, brand: dict, canvas: tuple[int, int], safe: dict, copy: Copy, logo: Path | None,
                media: Image.Image | None, ecfg: Settings | None = None, media_anchor: float = 0.5
                ) -> tuple[dict[str, Image.Image], dict[str, tuple[int, int, int, int]], dict]:
    ecfg = ecfg or load_settings("end_cards")
    ccfg = ecfg.get("components")
    layout = layout_of(ecfg.get("layouts")[end["layout"]], canvas)
    rect = safe_rect(canvas, safe)
    unit = min(canvas)
    gap = int(end.get("gap_share", ccfg["gap_share"]) * unit)  # a design may set its own rhythm
    widths = item_widths(layout, rect)
    align = {n: g["align"] for g in layout["groups"] for n in g["items"]}
    media_wh = None
    if layout.get("media_box"):
        x0, y0, x1, y1 = region_px(layout["media_box"], rect)
        media_wh = (int(x1 - x0) - int(0.1 * unit), int(y1 - y0) - int(0.1 * unit))
    lim = ecfg.get("limits")
    scale = ccfg["portrait_scale"] if orientation(canvas) == "portrait" else 1.0
    for _ in range(5):
        sprites = build_sprites(end, ccfg, ecfg.get("cta_styles"), brand, canvas, widths, copy, logo, media, media_wh,
                                align, scale, media_anchor)
        boxes, over = compose({k: v.size for k, v in sprites.items()}, layout, rect, int(gap * scale))
        if over <= 1.0 or scale <= lim["min_scale"]:
            break
        scale = max(lim["min_scale"], scale / over * 0.98)
    # a sprite wider than its column (its shadow, outline or button padding past a text fitted to the column)
    # is scaled down to the column, so nothing leaves the safe zone
    narrowed = {}
    for k, sp in list(sprites.items()):
        w = widths.get(k, int(rect[2] - rect[0])) if k != "cta_glow" else None
        if w and sp.width > w:
            narrowed[k] = round(w / sp.width, 3)
            sprites[k] = sp.resize((w, max(1, int(round(sp.height * w / sp.width)))), Image.LANCZOS)
            sprites[k].info.update({kk: vv for kk, vv in sp.info.items() if kk != "font_px"})
            if sp.info.get("font_px"):  # the drawn size after narrowing (QA EC-1)
                sprites[k].info["font_px"] = int(sp.info["font_px"] * w / sp.width)
    if narrowed:
        boxes, over = compose({k: v.size for k, v in sprites.items()}, layout, rect, int(gap * scale))
    return sprites, boxes, {"scale": round(scale, 3), "overflow": round(over, 3), "narrowed": narrowed}


def card_order(sprites: dict, boxes: dict, ecfg: Settings) -> list[str]:
    """Drawing order of the components; a CTA glow sits right under the CTA, centred on it (its box is added)."""
    order = [n for n in ecfg.get("components")["order"] if n in sprites]
    if "cta_glow" in sprites and "cta" in order:
        x0, y0, x1, y1 = boxes["cta"]
        g = sprites["cta_glow"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        boxes["cta_glow"] = (int(cx - g.width / 2), int(cy - g.height / 2), int(cx + g.width / 2),
                             int(cy + g.height / 2))
        order.insert(order.index("cta"), "cta_glow")
    return order


def draw_card(sprites: dict[str, Image.Image], boxes: dict, names: list[str], state: tuple,
              canvas: tuple[int, int]) -> Image.Image:
    img = Image.new("RGBA", canvas, (0, 0, 0, 0))
    for nm, (a, dx, dy, s) in zip(names, state, strict=True):
        x0, y0, x1, y1 = boxes[nm]
        place(img, sprites[nm], (x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, s, a)
    return img


def render_end_card(end: dict, brand: dict, canvas: tuple[int, int], safe: dict, copy: Copy, logo: Path | None,
                    media: Image.Image | None, bg_image: Image.Image | None, start: float, sec: float, fps: int,
                    out_dir: Path, ecfg: Settings | None = None, media_anchor: float = 0.5,
                    beat_points: list[tuple[float, str]] | None = None) -> EndCardRender:
    ecfg = ecfg or load_settings("end_cards")
    bgs = ecfg.get("backgrounds")
    bg_name = end["background"]
    bg = bgs[bg_name]
    if any(ly["type"] == "image" for ly in bg.get("layers", [])) and bg_image is None:
        bg_name = bg.get("fallback", "blur_glow")
        bg = bgs[bg_name]
    anim = ecfg.get("animations")[end["animation"]]
    end = {**end, "cta_loop": anim.get("loop")}
    sprites, boxes, fit = layout_card(end, brand, canvas, safe, copy, logo, media, ecfg, media_anchor)
    order = card_order(sprites, boxes, ecfg)
    snap = None
    base = cta_appear_sec(order, anim, sec)
    if base is not None and beat_points and "cta_beat" in ecfg.items:
        bc = ecfg.get("cta_beat")
        bc = {**bc, "max_delay_sec": min(bc["max_delay_sec"], bc["max_card_share"] * sec)}  # short cards
        snap = cta_on_beat(base, [(pt - start, k) for pt, k in beat_points], bc)
        if snap is not None and snap["shift"] > 0:
            anim = {**anim, "shift": snap["shift"]}
    runs = item_states(order, anim, sec, fps, canvas)
    seq = write_sequence(runs, lambda st: draw_card(sprites, boxes, order, st, canvas), out_dir, "end_card", fps,
                         start)
    still = background_still(bg, canvas, brand, bg_image, boxes, media, media_anchor)
    bg_png = None
    if still is not None:
        bg_png = out_dir / "end_card_bg.png"
        still.save(bg_png, compress_level=1)
    info = {"variant": end["variant"], "layout": end["layout"], "background": bg_name, "animation": end["animation"],
            "components": order, "boxes": {k: list(v) for k, v in boxes.items()}, "fit": fit,
            "copy": {"cta": copy.cta if "cta" in sprites else None,
                     "tagline": copy.tagline if "tagline" in sprites else None,
                     "platforms": copy.platforms if "platforms" in sprites else [],
                     "offers": copy.offers if "offer" in sprites else [],
                     "name_shown": ({k: sprites["brand_mark"].info.get(k) for k in ("name_shown", "font_px", "lines",
                                                                                    "why")}
                                    if "brand_mark" in sprites and "name_shown" in sprites["brand_mark"].info
                                    else None)},
            "chip_px": {k: sprites[k].info.get("font_px") for k in ("offer", "platforms") if k in sprites},
            "text_px": {k: sp.info.get("font_px") for k, sp in sprites.items() if sp.info.get("font_px")},
            "font_fallback": {k: sp.info["font_fallback"] for k, sp in sprites.items()
                              if sp.info.get("font_fallback")} or None,
            "platform_row": sprites["platforms"].info.get("shown") if "platforms" in sprites else None,
            "logo": "brand_mark" in sprites and logo is not None and logo.is_file(), "layer": seq.as_dict(),
            "cta_appear_sec": cta_appear_sec(order, anim, sec), "cta_beat": snap}
    return EndCardRender(seq, bg_png, bg["mode"], float(bg.get("darken", 1.0)), float(anim["bg_sec"]), info,
                         bg.get("reward"))


def cta_only_layer(cta: str, end: dict, brand: dict, canvas: tuple[int, int], safe: dict, start: float, end_t: float,
                   fps: int, out_dir: Path, ecfg: Settings | None = None) -> tuple[SeqLayer, dict]:
    """CTA button on the closing slot when there is no end card: just above the bottom safe edge, rising in."""
    ecfg = ecfg or load_settings("end_cards")
    ccfg = ecfg.get("components")["cta"]
    W, H = canvas
    unit = min(W, H)
    cols = end.get("colors") or {}
    sp = button_sprite(cta, ccfg, ecfg.get("cta_styles")[end["cta_style"]],
                       rgba(cols.get("cta_fill") or ccfg["fill"], 1.0, brand),
                       rgba(cols.get("cta_text") or ccfg["text_color"], 1.0, brand), int(ccfg["size_share"] * unit),
                       int(W * (1 - 2 * safe["side"])), end.get("lang"),
                       end.get("keep_case"))
    cy = (1 - safe["bottom"]) * H - sp.height / 2 - 0.02 * H
    box = (int(W / 2 - sp.width / 2), int(cy - sp.height / 2), int(W / 2 + sp.width / 2), int(cy + sp.height / 2))
    anim = ecfg.get("animations")["rise_stagger"]
    runs = item_states(["cta"], {**anim, "pulse": None}, end_t - start, fps, canvas)
    seq = write_sequence(runs, lambda st: draw_card({"cta": sp}, {"cta": box}, ["cta"], st, canvas), out_dir, "cta",
                         fps, start)
    return seq, {"cta": cta, "box": list(box), "layer": seq.as_dict()}


def card_plate(end: dict, brand: dict, canvas: tuple[int, int], backdrop: Image.Image, boxes: dict,
               bg_image: Image.Image | None = None, ecfg: Settings | None = None) -> Image.Image:
    """What lies under the components on the settled card: the closing picture as FFmpeg treats it (blur, freeze,
    reward zoom, darken) plus the background still. The contrast tests measure the copy against it."""
    ecfg = ecfg or load_settings("end_cards")
    W, H = canvas
    bgs = ecfg.get("backgrounds")
    bg = bgs[end["background"]]
    if any(ly["type"] == "image" for ly in bg.get("layers", [])) and bg_image is None:
        bg = bgs[bg.get("fallback", "blur_glow")]
    base = cover(backdrop.convert("RGB"), W, H)
    if bg["mode"] == "reward":  # the frozen reward frame, zoomed and lightly blurred (FFmpeg does it on video)
        z = bg["reward"]["zoom_end"]
        base = base.resize((int(W * z), int(H * z)), Image.LANCZOS)
        base = base.crop(((base.width - W) // 2, (base.height - H) // 2, (base.width - W) // 2 + W,
                          (base.height - H) // 2 + H))
        base = base.filter(ImageFilter.GaussianBlur(bg["reward"]["blur_share"] * min(W, H)))
    if bg["mode"] == "blur":
        base = base.filter(ImageFilter.GaussianBlur(0.035 * min(W, H)))
    if bg.get("darken", 1.0) < 1.0:
        base = Image.eval(base, lambda v, k=bg["darken"]: int(v * k))
    img = base.convert("RGBA")
    still = background_still(bg, canvas, brand, bg_image, boxes, backdrop)
    if still is not None:
        img.alpha_composite(still)
    return img


def preview_card(end: dict, brand: dict, canvas: tuple[int, int], safe: dict, copy: Copy, logo: Path | None,
                 backdrop: Image.Image, bg_image: Image.Image | None = None,
                 ecfg: Settings | None = None) -> Image.Image:
    """Final frame of the end card over a backdrop (panel preview, tests): the FFmpeg blur/freeze is imitated here."""
    ecfg = ecfg or load_settings("end_cards")
    end = {**end, "cta_loop": ecfg.get("animations")[end["animation"]].get("loop")}
    sprites, boxes, _ = layout_card(end, brand, canvas, safe, copy, logo, backdrop, ecfg)
    img = card_plate(end, brand, canvas, backdrop, boxes, bg_image, ecfg)
    order = card_order(sprites, boxes, ecfg)
    img.alpha_composite(draw_card(sprites, boxes, order, tuple((1.0, 0, 0, 1.0) for _ in order), canvas))
    return img
