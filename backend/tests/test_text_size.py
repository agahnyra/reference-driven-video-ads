"""Headline size floor and one size per style: a headline keeps its style size; a line too wide is re-wrapped into
up to max_lines lines first, the size drops only when no wrap fits and never below the format floor; a headline taller
than the free strip above a foreground moves the picture down where the framing allows, else it sits over the picture
at its style size with its over-footage background."""
from __future__ import annotations

import pytest

from app.core.rules import load_settings
from app.p5_render.framing import FULL, Placement
from app.p5_render.overlays import fit_lines, text_len
from app.p5_render.service import band_height, grow_band, text_size_warnings
from app.p5_render.style import resolve
from app.p5_render.textstyle import format_of, layout_text, size_floor, text_layer

TCFG = load_settings("text_styles")
PL = TCFG.get("placement")
FORMATS = {k: tuple(v) for k, v in load_settings("render").get("formats").items()}
STYLES = list(TCFG.get("styles"))
# planned headlines of one ad set, plus longer ones up to the planning length; no brand name, so each line has
# the same width whatever the brand is called
LINES = ["Play a card, reshape the map", "A procedural medieval map, hex by hex",
         "Build roads and bridges toward the exit", "Reach the exit before energy runs out",
         "Push on before your energy runs out", "This is a hex-grid roguelite deckbuilder", "Reach the exit in time",
         "Choose your traveler and start a run", "Spend run gold on new cards", "Drop a card, the terrain shifts"]


def _style(name: str, ar: str = "9:16"):
    return resolve("conversion", "instagram_reels", None, ar, {}, overrides={"text_style": name})


def _max_w(st, W: int) -> int:
    return W - 2 * int(st.safe["side"] * W)


def test_size_floor_covers_every_format_above_the_pixel_minimum():
    assert set(PL["min_size_share"]) == set(FORMATS)
    smallest = min(TCFG.get("styles")[s].get("size_share", TCFG.get("style_defaults")["size_share"]) for s in STYLES)
    assert all(v >= smallest for v in PL["min_size_share"].values())
    assert all(v * min(wh) > PL["min_font_px"] for v, wh in ((PL["min_size_share"][k], FORMATS[k]) for k in FORMATS))


def test_format_of_a_canvas():
    assert format_of((1080, 1920)) == "9:16" and format_of((1920, 1080)) == "16:9" and format_of((7, 7)) is None
    assert size_floor("9:16", TCFG) == PL["min_size_share"]["9:16"] and size_floor(None, TCFG) is None


def test_a_too_wide_line_is_rewrapped_before_the_size_drops():
    f = "Anton-Regular.ttf"
    text = "HEXLON, A HEXGRID ROGUELITE DECKBUILDER"
    lines, fo = fit_lines(text, f, 90, 40, 700, 0.0, 12, 0.94)  # one line, too wide: shrinks
    assert fo.size < 90 and len(lines) == 1
    lines, fo = fit_lines(text, f, 90, 40, 700, 0.0, 12, 0.94, max_lines=3)
    assert fo.size == 90 and 2 <= len(lines) <= 3 and max(text_len(fo, ln) for ln in lines) <= 700


@pytest.mark.parametrize("ar", list(FORMATS))
@pytest.mark.parametrize("style", STYLES)
def test_one_size_per_style_and_never_below_the_floor(style, ar):
    """Every planned headline of the set draws at the style's size in every format, inside the safe width."""
    W, H = FORMATS[ar]
    st = _style(style, ar)
    floor = size_floor(ar, TCFG)
    sizes = set()
    for t in LINES:
        for over in (True, False):
            lay = layout_text(t, st.text, min(W, H), _max_w(st, W), over, "Hexlon", TCFG, floor)
            assert lay.floor_met and lay.size >= lay.floor_px >= int(min(floor, st.text["size_share"]) * min(W, H))
            assert lay.block_w <= _max_w(st, W) + 1
            assert lay.n_lines <= PL["max_lines"]
            sizes.add(lay.size)
    assert sizes == {int(st.text["size_share"] * min(W, H))}, (style, ar, sizes)


def test_a_word_wider_than_the_box_at_the_floor_is_reported():
    st = _style("kinetic_words")
    W, H = FORMATS["9:16"]
    word = "Wwwwwwwwwwwwwwwwwwwwwwwwwwwwwww"
    lay = layout_text(word, st.text, W, _max_w(st, W), True, None, TCFG, size_floor("9:16", TCFG))
    assert not lay.floor_met and lay.block_w <= _max_w(st, W) + 1  # smaller than the floor, never off the screen
    info = [{"render": {"text_layer": {"size": {"font_px": lay.size, "floor_px": lay.floor_px, "floor_met": False}}}},
            {"render": {"text_layer": {"size": {"font_px": 90, "floor_px": 62, "floor_met": True}}}}, {"render": {}}]
    w = text_size_warnings(info)
    assert len(w) == 1 and w[0]["slots"] == [0] and w[0]["rule"] == "text_size_floor" and w[0]["level"] == "warning"


def test_a_headline_taller_than_the_band_keeps_its_size_over_the_picture(tmp_path):
    """A 197 px strip above a stacked foreground and a 3-line headline: the headline keeps 90 px instead of 56."""
    st = _style("bold_outline")
    W, H = FORMATS["9:16"]
    text = "Build roads and bridges toward the exit"
    _, info = text_layer(text, st.text, st.brand, (W, H), st.safe, (293, 490), False, "Hexlon", 0.0, 0.4, False, 5,
                         tmp_path / "a", "a")
    assert info["font_px"] == info["size"]["style_px"] == 90 and info["size"]["where"] == "over the picture"
    assert info["block"][1] >= st.safe["top"] * H - 1
    tall = band_height(text, st.text, (W, H), "Hexlon", st.safe)
    _, info = text_layer(text, st.text, st.brand, (W, H), st.safe, (293, 293 + tall), False, "Hexlon", 0.0, 0.4,
                         False, 5, tmp_path / "b", "b")
    assert info["font_px"] == 90 and info["size"]["where"] == "band"
    assert 293 - 1 <= info["block"][1] and info["block"][3] <= 293 + tall + 1


def _pl(top: int, fh: int) -> Placement:
    return Placement("stacked", FULL, (top, fh), [5, 4])


def test_the_band_grows_by_moving_the_picture_down_within_the_cover_line():
    H, line, band_min = 1920, 0.8 * 1920, int(0.08 * 1920)
    p = _pl(490, 864)  # a 197 px strip, the headline needs 361 px
    why = grow_band(p, 361, 293, band_min, line, H)
    assert p.fg == (654, 864) and "moved down 164px" in why
    assert p.fg[0] - 293 >= 361 and p.fg[0] + p.fg[1] <= line  # the band holds it, the picture stays above the line
    p = _pl(490, 1080)  # 1:1 tall: moving down would cross the cover line → over the picture, unmoved
    why = grow_band(p, 361, 293, band_min, line, H)
    assert p.fg == (490, 1080) and "over the picture" in why
    p = _pl(420, 864)  # a strip thinner than band_min is not a band: the headline is over the picture already
    assert grow_band(p, 361, 293, band_min, line, H) is None and p.fg == (420, 864)
    p = _pl(700, 864)  # the band already holds it
    assert grow_band(p, 361, 293, band_min, line, H) is None and p.fg == (700, 864)
    assert grow_band(Placement("fill", FULL, None), 361, 293, band_min, line, H) is None
    p = _pl(490, 1300)  # already past the line: may not move lower
    assert "over the picture" in grow_band(p, 361, 293, band_min, line, H) and p.fg == (490, 1300)


def test_grown_band_tops_are_even():
    p = _pl(491, 864)
    grow_band(p, 360, 293, 154, 1536.0, 1920)
    assert p.fg[0] % 2 == 0 and p.fg[0] - 293 >= 360


def test_the_gap_under_the_headline_uses_only_the_room_left():
    p = _pl(490, 864)  # 654 + 864 = 1518: 18 px of room above the cover line, 24 px of gap wanted
    grow_band(p, 361, 293, 154, 1536.0, 1920, pad=24)
    assert p.fg == (672, 864) and isinstance(p.fg[0], int) and p.fg[0] + p.fg[1] <= 1536
    p = _pl(490, 700)  # plenty of room: the full gap
    grow_band(p, 361, 293, 154, 1536.0, 1920, pad=24)
    assert p.fg == (678, 700)


@pytest.mark.parametrize("style", STYLES)
def test_a_hyphenated_compound_is_never_broken_at_its_hyphen(style):
    """A hyphenated word such as HEX-GRID stays one token on one line, never "HEX- / GRID"."""
    from app.p5_render.ffmpeg import wrap

    W, H = FORMATS["9:16"]
    st = _style(style)
    text = "Hexlon, a hex-grid roguelite deckbuilder"
    lay = layout_text(text, st.text, min(W, H), _max_w(st, W), True, "Hexlon", TCFG, size_floor("9:16", TCFG))
    shown = [w.text for w in lay.words]
    assert any(w.lower() == "hex-grid" for w in shown) and not any(w.endswith("-") for w in shown), shown
    assert lay.floor_met and lay.block_w <= _max_w(st, W) + 1
    for width in range(4, 41):
        assert all(not ln.endswith("-") for ln in wrap(text, width).split("\n")), width
    assert wrap("well-known self-paced roguelite", 10).split("\n") == ["well-known", "self-paced", "roguelite"]
