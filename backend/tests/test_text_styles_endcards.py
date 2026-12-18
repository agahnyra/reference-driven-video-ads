"""Text styles and the modular end card (pure units): preset resolution, key-word choice,
animation timelines, glyph fallback, end-card composition inside the safe zone and the animation settle rule."""
from __future__ import annotations

import pytest
from PIL import Image

from app.core.rules import load_settings
from app.p5_render.endcard import (
    Copy,
    background_still,
    compose,
    item_states,
    layout_card,
    orientation,
    region_px,
    safe_rect,
)
from app.p5_render.style import end_card_kit, resolve
from app.p5_render.textstyle import TextState, layout_text, split_emphasis, timeline

STYLES = list(load_settings("text_styles").get("styles"))
VARIANTS = list(load_settings("end_cards").get("variants"))
FORMATS = {"9:16": (1080, 1920), "4:5": (1080, 1350), "16:9": (1920, 1080)}
RULE = load_settings("text_styles").get("emphasis_rule")
PACING = load_settings("text_styles").get("pacing")


# --------------------------------------------------------------------------- resolution
def test_brand_kit_text_style_and_end_card_object_win_over_rules():
    kit = {"text_style": "comic_burst", "end_card": {"variant": "split_frame", "background": "brand_gradient",
                                                     "components": {"platforms": False}, "sec": 9.0,
                                                     "tagline": "Build a kingdom", "cta_style": "square"}}
    s = resolve("sharing", "instagram_reels", None, "9:16", kit)
    assert s.text["name"] == "comic_burst" and s.text["font"] == "Bangers-Regular.ttf"
    assert s.end["variant"] == "split_frame" and s.end["layout"] == "split" and s.end["background"] == "brand_gradient"
    assert s.end["components"]["platforms"] is False and s.end["components"]["media"] is True
    assert s.end["sec"] == load_settings("end_cards").get("limits")["sec_max"]  # clamped
    assert s.end["tagline"] == "Build a kingdom" and s.end["cta_style"] == "square"
    assert "brand_kit → text_style:comic_burst" in s.trace and "brand_kit → end_card variant:split_frame" in s.trace


def test_render_override_wins_and_unknown_names_are_ignored():
    kit = {"text_style": "comic_burst", "end_card": {"variant": "split_frame"}}
    s = resolve("conversion", "x", None, "16:9", kit, overrides={"text_style": "typewriter",
                                                                  "end_card_variant": "classic_dark"})
    assert s.text["name"] == "typewriter" and s.end["variant"] == "classic_dark"
    s2 = resolve("conversion", "x", None, "16:9", kit, overrides={"text_style": "nope", "end_card_variant": "nope"})
    assert s2.text["name"] == "comic_burst" and s2.end["variant"] == "split_frame"
    assert any("unknown, ignored" in t for t in s2.trace)


def test_a_boolean_end_card_in_the_brand_kit_is_accepted():
    assert end_card_kit({"end_card": False}) == {"enabled": False}
    assert end_card_kit({}) == {}
    assert resolve("conversion", "x", None, "9:16", {"end_card": True}).end["enabled"] is True


@pytest.mark.parametrize("goal,style,variant", [("conversion", "clean_box", "reward_card"),  # PQ-10:
                                                ("sharing", "white_pills", "reward_card"),  # every goal ends on the
                                                ("awareness", "cinematic_band", "reward_card"),  # reward frame
                                                ("skippable", "bold_outline", "reward_card")])
def test_default_per_video_type(goal, style, variant):
    s = resolve(goal, "instagram_reels", None, "9:16")
    assert s.text["name"] == style and s.end["variant"] == variant


def test_every_variant_names_existing_parts():
    cfg = load_settings("end_cards")
    for v in cfg.get("variants").values():
        assert v["layout"] in cfg.get("layouts") and v["background"] in cfg.get("backgrounds")
        assert v["animation"] in cfg.get("animations")
        assert set(v["components"]) <= set(cfg.get("components")["order"])


# --------------------------------------------------------------------------- key word
def test_emphasis_markup_then_product_then_longest_content_word():
    assert split_emphasis("Build your *village* today", RULE, "Hexlon") == (["Build", "your", "village", "today"], {2})
    assert split_emphasis("Play Hexlon now", RULE, "Hexlon")[1] == {1}
    assert split_emphasis("Unlock farms, mines and towers", RULE, None)[1] == {4}  # "towers" (6) beats "Unlock" (6)
    assert split_emphasis("Go and win", RULE, None)[1] == set()  # nothing long enough


# --------------------------------------------------------------------------- timelines
@pytest.mark.parametrize("name", STYLES)
@pytest.mark.parametrize("first", [True, False])
def test_timeline_covers_the_layer_and_ends_invisible(name, first):
    spec = resolve("conversion", "x", None, "9:16", {"text_style": name}).text
    runs, kind = timeline(spec["animation"], PACING, 6, 32, 75, 30, first, 30)
    assert sum(n for _, n in runs) == 75
    if spec["animation"]["out"] == "fade":
        assert runs[-1][0].alpha == 0.0
    st0 = runs[0][0]
    if first:  # the hook is readable on frame 0
        assert st0.alpha == 1.0 and 1.0 <= st0.scale <= 1.1 and st0.wipe == 1.0  # may settle from 1.06×
        assert st0.words != 0 and st0.chars != 0 and (st0.words < 0 or st0.last_alpha == 1.0)


def test_word_reveal_respects_pacing_and_ends_early():
    anim = resolve("conversion", "x", None, "9:16", {"text_style": "kinetic_words"}).text["animation"]
    runs, _ = timeline(anim, PACING, 6, 30, 90, 30, False, 0)
    frames = []
    for st, n in runs:
        frames += [st] * n
    full = next(i for i, st in enumerate(frames) if st.words in (-1, 6) and st.last_alpha == 1.0)
    assert full / 30 <= PACING["reveal_max_share"] * 90 / 30 + 0.1
    first_word2 = next(i for i, st in enumerate(frames) if st.words == 2)
    assert PACING["word_sec_min"] - 0.04 <= first_word2 / 30 <= PACING["word_sec_max"] + 0.04


def test_typewriter_and_karaoke_states():
    tw = resolve("conversion", "x", None, "9:16", {"text_style": "typewriter"}).text["animation"]
    runs, _ = timeline(tw, PACING, 5, 30, 90, 30, False, 0)
    chars = [st.chars for st, _ in runs if st.chars > 0]
    assert chars == sorted(chars) and chars[-1] == 30
    kh = resolve("conversion", "x", None, "9:16", {"text_style": "karaoke_highlight"}).text["animation"]
    runs, _ = timeline(kh, PACING, 4, 20, 90, 30, False, 0)
    assert [st.active for st, _ in runs if st.active >= 0] == [0, 1, 2, 3]


# --------------------------------------------------------------------------- drawing
@pytest.mark.parametrize("name", STYLES)
@pytest.mark.parametrize("ar", list(FORMATS))
def test_every_style_lays_out_inside_the_side_margins(name, ar):
    from app.p5_render.textstyle import placement, render_state

    W, H = FORMATS[ar]
    s = resolve("conversion", "instagram_reels", None, ar, {"text_style": name})
    side = int(s.safe["side"] * W)
    lay = layout_text("Unlock farms, mines and towers today", s.text, min(W, H), W - 2 * side, True, "Hexlon")
    assert lay.box_w <= W - 2 * side + 2
    center = placement(lay, (W, H), s.safe, None, 0.025)
    assert center[1] - lay.box_h / 2 >= s.safe["top"] * H - 1
    img = render_state(lay, s.text, s.brand, TextState(), (W, H), center)
    bb = img.getchannel("A").getbbox()
    assert bb is not None and bb[1] >= 0


def test_missing_glyphs_fall_back_to_a_complete_font():
    s = resolve("conversion", "x", None, "9:16", {"text_style": "marker_note"})
    lay = layout_text("Şehrini kur, ağını genişlet", s.text, 1080, 900, True, None)
    assert lay.fallback and lay.font_name == load_settings("text_styles").get("placement")["fallback_font"]
    assert not layout_text("Build your town", s.text, 1080, 900, True, None).fallback


# --------------------------------------------------------------------------- end card
def _copy(**kw) -> Copy:
    base = {"product": "Hexlon", "brand": "Orba Games", "cta": "Play free now",
            "tagline": "Build a kingdom, hex by hex", "platforms": ["Steam", "App Store", "Google Play"]}
    return Copy(**{**base, **kw})


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("ar", list(FORMATS))
def test_end_card_components_inside_safe_zone_without_overlap(variant, ar):
    canvas = FORMATS[ar]
    s = resolve("conversion", "instagram_reels", None, ar, overrides={"end_card_variant": variant})
    frame = Image.new("RGB", (1920, 1080), (90, 120, 60))
    sprites, boxes, fit = layout_card(s.end, s.brand, canvas, s.safe, _copy(), None, frame)
    x0, y0, x1, y1 = safe_rect(canvas, s.safe)
    for name, (a, b, c, d) in boxes.items():
        assert a >= x0 - 1 and b >= y0 - 1 and c <= x1 + 1 and d <= y1 + 1, (name, boxes[name])
    items = list(boxes.values())
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            assert a[3] <= b[1] or b[3] <= a[1] or a[2] <= b[0] or b[2] <= a[0], (variant, boxes)
    assert "cta" in boxes and fit["overflow"] <= 1.0


def test_components_follow_switches_and_content():
    s = resolve("conversion", "instagram_reels", None, "9:16", overrides={"end_card_variant": "centered_glow"})
    sprites, _, _ = layout_card(s.end, s.brand, (1080, 1920), s.safe, _copy(brand="Hexlon", platforms=[]), None, None)
    assert "brand_line" not in sprites  # same as the product name
    assert "platforms" not in sprites  # no platforms in the brand kit
    assert {"brand_mark", "tagline", "cta"} <= set(sprites)
    off = {**s.end, "components": {**s.end["components"], "tagline": False}}
    sprites, _, _ = layout_card(off, s.brand, (1080, 1920), s.safe, _copy(), None, None)
    assert "tagline" not in sprites


def test_logo_replaces_the_wordmark(tmp_path):
    logo = tmp_path / "logo.png"
    Image.new("RGBA", (400, 200), (200, 30, 30, 255)).save(logo)
    s = resolve("conversion", "x", None, "9:16")
    sprites, _, _ = layout_card(s.end, s.brand, (1080, 1920), s.safe, _copy(), logo, None)
    w, h = sprites["brand_mark"].size
    assert 1.6 < w / h < 2.4  # the logo's aspect, not a text block


def test_overflowing_region_shrinks_the_components():
    s = resolve("conversion", "x", None, "16:9", overrides={"end_card_variant": "logo_top_cta_bottom"})
    tiny = {"top": 0.3, "bottom": 0.3, "side": 0.05}
    _, boxes, fit = layout_card(s.end, s.brand, (1920, 1080), tiny, _copy(tagline="A very long tagline " * 2), None,
                                None)
    assert fit["scale"] < 1.0


def test_compose_aligns_and_stacks_in_order():
    layout = {"groups": [{"region": [0, 0, 1, 1], "valign": "bottom", "align": "left", "items": ["a", "b"]}]}
    boxes, over = compose({"a": (100, 50), "b": (200, 40)}, layout, (0, 0, 1000, 1000), 10)
    assert boxes["a"] == (0, 900, 100, 950) and boxes["b"] == (0, 960, 200, 1000) and over < 1
    assert region_px([0.5, 0.5, 1, 1], (100, 100, 300, 300)) == (200, 200, 300, 300)
    assert orientation((1920, 1080)) == "landscape" and orientation((1080, 1350)) == "portrait"


def test_animation_settles_before_60_percent_and_only_the_cta_pulses():
    anim = load_settings("end_cards").get("animations")["rise_stagger"]
    names = ["brand_mark", "tagline", "cta", "platforms", "brand_line"]
    runs = item_states(names, anim, 1.6, 30, (1080, 1920))
    settle = int(0.6 * 1.6 * 30)
    for st, _ in runs[settle:]:
        for nm, (a, dx, dy, s) in zip(names, st, strict=True):
            assert a == 1.0 and dx == 0 and dy == 0
            if nm != "cta":
                assert s == 1.0
    assert max(st[2][3] for st, _ in runs) > 1.0  # the CTA pulse
    assert runs[0][0][0][0] == 0.0  # first frame: nothing shown yet


def test_group_scrim_darkens_below_the_components_only():
    bg = load_settings("end_cards").get("backgrounds")["freeze_scrim"]
    still = background_still(bg, (1080, 1920), {"primary_color": "#E8B33A"}, None, {"cta": (100, 1000, 900, 1100)})
    assert still.getpixel((540, 500))[3] == 0 and still.getpixel((540, 1200))[3] > 150
