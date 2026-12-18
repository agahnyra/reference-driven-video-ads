"""Top scrim behind a headline over the picture (design §13.8): with one fixed, centred picture area a headline can
sit on a game HUD. A style without its
own plate gets a soft, full-width dark gradient from the picture's top edge to below the last line; its opacity keeps
WCAG 4.5:1 for every text colour drawn on it even over pure white footage; it never reaches the top bar."""
from __future__ import annotations

import pytest
from PIL import Image

from app.core.rules import load_settings
from app.p5_render.effects import content_safe, progress_bar_box
from app.p5_render.overlays import rgba
from app.p5_render.style import resolve
from app.p5_render.textstyle import (
    contrast_ratio,
    luminance,
    scrim_alpha,
    scrim_geometry,
    scrim_image,
    text_layer,
)

TCFG = load_settings("text_styles")
SCFG = TCFG.get("over_picture_scrim")
PCFG = load_settings("edit_tools").get("progress_bar_layout")
FORMATS = {k: tuple(v) for k, v in load_settings("render").get("formats").items()}
STYLES = list(TCFG.get("styles"))
TEXT = "Reach the exit in time"


def _st(style: str, ar: str = "9:16"):
    return resolve("conversion", "instagram_reels" if ar == "9:16" else "meta_ads", None, ar,
                   overrides={"text_style": style})


def _layer(style, tmp_path, ar="9:16", band=None, over=True, picture_top=284):
    W, H = FORMATS[ar]
    st = _st(style, ar)
    box = progress_bar_box(W, H, ar, "top", st.safe, PCFG)
    ts = content_safe(st.safe, box, H, PCFG["content_gap_share"])
    _, info = text_layer(TEXT, st.text, st.brand, (W, H), ts, band, over, "Hexlon", 0.0, 1.0, False, 10,
                         tmp_path / style, "t", picture_top=picture_top, floor_y=box.y + box.h)
    return st, box, info


def test_wcag_contrast_golden_values():
    assert contrast_ratio((255, 255, 255), (0, 0, 0)) == pytest.approx(21.0)
    assert contrast_ratio((0, 0, 0), (255, 255, 255)) == pytest.approx(21.0)
    assert luminance((255, 255, 255)) == pytest.approx(1.0) and luminance((0, 0, 0)) == 0.0
    assert contrast_ratio((118, 118, 118), (255, 255, 255)) == pytest.approx(4.54, abs=0.01)  # the classic AA grey


def test_alpha_keeps_the_contrast_over_pure_white():
    a, met = scrim_alpha([(255, 255, 255)], SCFG)
    assert a == SCFG["alpha"] and met  # white text needs only ~0.54: the configured 0.7 stands
    yellow = (240, 176, 48)
    a, met = scrim_alpha([(255, 255, 255), yellow], SCFG)
    v = 255 * (1 - a)
    assert met and a > SCFG["alpha"] and contrast_ratio(yellow, (v, v, v)) >= SCFG["min_contrast"]
    a, met = scrim_alpha([(60, 60, 60)], SCFG)  # dark text cannot reach 4.5:1 on a dark scrim: capped, reported
    assert a == SCFG["max_alpha"] and not met


@pytest.mark.parametrize("style", STYLES)
def test_a_plain_headline_over_the_picture_gets_the_scrim(style, tmp_path):
    st, box, info = _layer(style, tmp_path)
    W, H = FORMATS["9:16"]
    if info["background"] not in SCFG["backgrounds"]:
        assert info["scrim"] is None  # a box, pills, tape or band is its own backing
        return
    sc = info["scrim"]
    assert sc is not None and sc["top_px"] == 284 and sc["full_from_px"] == 284  # from the picture's top edge
    assert sc["hold_to_px"] >= info["block"][3] and sc["until_px"] > sc["hold_to_px"]
    assert sc["contrast_met_on_white"] and sc["alpha"] >= SCFG["alpha"]
    lb = info["layer"]["box"]
    assert lb[0] == 0 and lb[2] == W and lb[1] >= box.y + box.h  # full width, below the bar
    colors = [rgba(st.text["color"], 1.0, st.brand)]
    if info["emphasis"] and st.text["emphasis"]["mode"] == "color":
        colors.append(rgba(st.text["emphasis"]["color"], 1.0, st.brand))
    v = 255 * (1 - sc["alpha"])
    assert all(contrast_ratio(c, (v, v, v)) >= SCFG["min_contrast"] for c in colors)


def test_scrim_pixels_hold_behind_every_line_over_white(tmp_path):
    """Composite the scrim over a pure white frame (worst case): every row from the picture top to under the last
    line has contrast >= 4.5:1 against white text and the brand key-word colour."""
    W, H = FORMATS["9:16"]
    st, _, info = _layer("bold_outline", tmp_path)
    sc = info["scrim"]
    geo = scrim_geometry((info["block"][1], info["block"][3]), info["font_px"], 284, 16, SCFG, sc["alpha"])
    frame = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    frame.alpha_composite(scrim_image((W, H), geo, st.brand))
    colors = [(255, 255, 255), rgba(st.text["emphasis"]["color"], 1.0, st.brand)]
    for y in range(info["block"][1], info["block"][3] + 1):
        px = frame.getpixel((W // 2, y))
        assert min(contrast_ratio(c, px) for c in colors) >= SCFG["min_contrast"], (y, px)
    assert frame.getpixel((0, geo.top - 1))[:3] == (255, 255, 255)  # nothing above the picture edge
    assert frame.getpixel((0, geo.until + 1))[:3] == (255, 255, 255)  # faded out under the text


def test_no_scrim_in_a_band_or_when_not_over_the_picture(tmp_path):
    _, _, info = _layer("bold_outline", tmp_path, band=(316, 700), over=False)
    assert info["size"]["where"] == "band" and info["scrim"] is None


@pytest.mark.parametrize("ar", list(FORMATS))
def test_full_canvas_picture_the_scrim_fades_in_below_the_bar(ar, tmp_path):
    """A fill picture starts at y 0, under the bar: the scrim starts below the bar with a fade-in instead."""
    _, box, info = _layer("bold_outline", tmp_path, ar=ar, picture_top=0)
    sc = info["scrim"]
    assert sc["top_px"] >= box.y + box.h and sc["full_from_px"] <= info["block"][1]
    assert info["layer"]["box"][1] >= box.y + box.h


def test_scrim_contrast_meets_wcag_aa():
    assert SCFG["min_contrast"] >= 4.5
    assert SCFG["alpha"] <= SCFG["max_alpha"] < 1 and SCFG["backgrounds"] == ["none"]
