"""Still previews of a text style and an end card (panel brand-kit card, contact sheets).

The same drawing code as the render is used, so the preview is what the video shows once the animation has
settled."""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from app.core.rules import load_settings
from app.p5_render.endcard import Copy, preview_card
from app.p5_render.overlays import cover
from app.p5_render.style import resolve
from app.p5_render.textstyle import TextState, layout_text, placement, render_state


def canvas_of(aspect_ratio: str) -> tuple[int, int]:
    w, h = load_settings("render").get("formats")[aspect_ratio]
    return int(w), int(h)


def preview_text(text: str, kit: dict, aspect_ratio: str, channel: str, backdrop: Image.Image, product: str | None,
                 text_style: str | None = None, goal: str | None = None, state: TextState | None = None,
                 language: str | None = None) -> Image.Image:
    st = resolve(goal, channel, None, aspect_ratio, kit, overrides={"text_style": text_style} if text_style else None,
                 language=language)
    W, H = canvas_of(aspect_ratio)
    tcfg = load_settings("text_styles")
    side = int(st.safe["side"] * W)
    lay = layout_text(text, st.text, min(W, H), W - 2 * side, True, product, tcfg)
    center = placement(lay, (W, H), st.safe, None, tcfg.get("placement")["band_gap_share"])
    img = cover(backdrop.convert("RGB"), W, H).convert("RGBA")
    img.alpha_composite(render_state(lay, st.text, st.brand, state or TextState(), (W, H), center))
    return img


def preview_end_card(kit: dict, aspect_ratio: str, channel: str, backdrop: Image.Image, product: str,
                     brand_name: str | None, cta: str | None, logo: Path | None, variant: str | None = None,
                     goal: str | None = None, bg_image: Image.Image | None = None,
                     language: str | None = None) -> Image.Image:
    st = resolve(goal, channel, None, aspect_ratio, kit, overrides={"end_card_variant": variant} if variant else None,
                 language=language)
    ec = st.end
    copy = Copy(product, brand_name, ec.get("cta_text") or cta, ec.get("tagline"), ec.get("platforms") or [])
    return preview_card(ec, st.brand, canvas_of(aspect_ratio), st.safe, copy, logo, backdrop, bg_image)


def project_backdrop(db, project, clip_id: int | None = None) -> Image.Image:
    """A real frame of the project for the preview: the given clip's thumbnail, else the first included clip's,
    else a neutral gradient."""
    from sqlalchemy import select

    from app.core import storage
    from app.models import Clip, Media, Shot
    from app.p5_render.overlays import linear_gradient

    q = (select(Clip, Media).join(Shot, Shot.shot_id == Clip.shot_id).join(Media, Media.media_id == Shot.media_id)
         .where(Media.project_id == project.project_id, Clip.library_status == "included"))
    rows = list(db.execute(q.where(Clip.clip_id == clip_id))) if clip_id else []
    rows = rows or list(db.execute(q.order_by(Clip.clip_id).limit(8)))
    for clip, media in rows:
        if not media.proxy_path:
            continue
        p = storage.abspath(f"{Path(media.proxy_path).parent.as_posix()}/thumbs/clip_{clip.clip_id}.jpg")
        if p.is_file():
            return Image.open(p).convert("RGB")
    return linear_gradient((960, 540), (40, 52, 64, 255), (12, 14, 18, 255), 90).convert("RGB")


def brand_kit_preview_png(db, project, body) -> bytes:
    """PNG of the text style or end card the panel is editing (unsaved brand kit included)."""
    import io

    from sqlalchemy import select

    from app.core import storage
    from app.models import Brief, Media

    kit = body.brand_kit.model_dump(exclude_none=True)
    ec = kit.get("end_card") if isinstance(kit.get("end_card"), dict) else {}
    brief = db.scalar(select(Brief).where(Brief.project_id == project.project_id).order_by(Brief.brief_id.desc()))
    product = brief.product_name if brief else project.name
    if body.kind == "text":
        bd = project_backdrop(db, project, kit.get("intro_clip_id"))
        img = preview_text(body.text or "Build your kingdom, hex by hex", kit, body.aspect_ratio, body.channel, bd,
                           product, body.text_style)
    else:
        bd = project_backdrop(db, project, kit.get("outro_clip_id"))
        logo = None
        if kit.get("logo_media_id"):
            m = db.get(Media, kit["logo_media_id"])
            if m is not None and m.project_id == project.project_id and storage.abspath(m.file_path).is_file():
                logo = storage.abspath(m.file_path)
        photo = None
        if ec.get("background_media_id"):
            m = db.get(Media, ec["background_media_id"])
            if m is not None and m.project_id == project.project_id and storage.abspath(m.file_path).is_file():
                photo = Image.open(storage.abspath(m.file_path)).convert("RGB")
        sugg = load_settings("end_cards").get("copy")["cta_suggestions"]
        conv = project.category.conversion_type if project.category else None
        cta = (brief.cta_text if brief and brief.cta_text else None) or (sugg.get(conv) or next(iter(sugg.values())))[0]
        img = preview_end_card(kit, body.aspect_ratio, body.channel, bd, product, brief.brand_name if brief else None,
                               cta, logo, body.end_card_variant, bg_image=photo)
    img = img.convert("RGB")
    img.thumbnail((720, 720))
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    return buf.getvalue()
