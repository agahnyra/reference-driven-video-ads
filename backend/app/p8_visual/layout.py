"""DFD 8.0 layout template (visual.json -> layouts): a real frame covers the canvas (horizontal anchor from the
product position tag, as in the video render), the headline sits in the free area the model observed, the CTA button
near the bottom (above the channel's bottom safe zone) and the project logo. No new imagery is generated (report §1.5).

The headline is drawn in the resolved text style (text_styles.json: preset/goal rule → brand kit) and the CTA in
the end-card button style (end_cards.json: cta component + cta_style), so a static visual looks like the videos of
the same project.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from app.core.rules import load_settings
from app.p5_render.endcard import button_sprite, orientation
from app.p5_render.overlays import rgba
from app.p5_render.style import Style
from app.p5_render.textstyle import TextState, layout_text, render_state


def cover(img: Image.Image, w: int, h: int, anchor: float) -> Image.Image:
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, round(img.width * s)), max(h, round(img.height * s))
    img = img.resize((nw, nh), Image.Resampling.LANCZOS)
    x = round((nw - w) * anchor)
    y = round((nh - h) / 2)
    return img.crop((x, y, x + w, y + h))


def render_visual(frame: Path, out: Path, size: tuple[int, int], anchor: float, headline: str, cta: str,
                  area: str, layout: dict, style: Style, product: str | None = None, logo: Path | None = None) -> dict:
    W, H = size
    unit = min(W, H)
    safe = style.safe
    canvas = cover(Image.open(frame).convert("RGB"), W, H, anchor).convert("RGBA")
    margin = round(unit * layout["margin_share"])
    side = max(margin, int(safe["side"] * W))
    gap = round(H * layout["headline_gap_share"])

    # CTA button in the end-card CTA style, centred at cta_y_share but never inside the bottom safe zone
    ecfg = load_settings("end_cards")
    comp = ecfg.get("components")
    ccfg = comp["cta"]
    cols = style.end.get("colors") or {}
    scale = comp["portrait_scale"] if orientation((W, H)) == "portrait" else 1.0
    btn = button_sprite(cta, ccfg, ecfg.get("cta_styles")[style.end["cta_style"]],
                        rgba(cols.get("cta_fill") or ccfg["fill"], 1.0, style.brand),
                        rgba(cols.get("cta_text") or ccfg["text_color"], 1.0, style.brand),
                        int(ccfg["size_share"] * unit * scale * layout["cta_scale"]), W - 2 * side,
                        style.language, style.keep_case)
    cy = min(H * layout["cta_y_share"], (1 - safe["bottom"]) * H - btn.height / 2 - gap)
    bx, by = (W - btn.width) // 2, int(cy - btn.height / 2)
    canvas.alpha_composite(btn, (bx, by))

    # headline in the resolved text style, in the observed free area (none → top)
    spec = style.text
    tcfg = load_settings("text_styles")
    lay = layout_text(headline, {**spec, "size_share": spec["size_share"] * layout["headline_scale"]}, unit,
                      W - 2 * side, True, product, tcfg)
    placed = "bottom" if area == "bottom" else "top"
    if placed == "top":
        hy = max(margin, safe["top"] * H + gap) + lay.box_h / 2
    else:
        hy = by - gap - lay.box_h / 2
    text = render_state(lay, spec, style.brand, TextState(), (W, H), (W / 2, hy))
    canvas.alpha_composite(text)
    tb = text.getchannel("A").getbbox() or (0, 0, 0, 0)

    logo_box = None
    if logo is not None and logo.is_file():
        lg = Image.open(logo).convert("RGBA")
        lw = round(W * layout["logo_width_share"])
        lg = lg.resize((lw, max(1, round(lg.height * lw / lg.width))), Image.Resampling.LANCZOS)
        ly = max(margin, int(safe["top"] * H)) if placed == "bottom" else by - gap - lg.height
        if placed == "top" and ly < tb[3] + gap:  # no room between headline and button: skip rather than overlap
            ly = None
        if ly is not None:
            lx = (W - lw) // 2
            canvas.alpha_composite(lg, (lx, ly))
            logo_box = [lx, ly, lx + lw, ly + lg.height]

    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out, "PNG", optimize=True)
    return {"size": [W, H], "crop_anchor": anchor, "headline_area_observed": area, "headline_placed": placed,
            "headline_box": list(tb), "cta_box": [bx, by, bx + btn.width, by + btn.height], "logo_box": logo_box,
            "text_style": spec["name"], "font": lay.font_name, "font_px": lay.size, "background": lay.bg,
            "emphasis": lay.emphasis, "cta_style": style.end["cta_style"], "style_trace": style.trace}
