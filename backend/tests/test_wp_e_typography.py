"""WP-E E4: hook settle entry, kinetic word pop, TikTok safe zones, Turkish letters, one tagline statement
(F3x design §23)."""
import pytest

from app.core.rules import load_settings
from app.p5_render.endcard import first_statements
from app.p5_render.overlays import has_glyphs
from app.p5_render.style import resolve, text_style_spec
from app.p5_render.textstyle import TextState, draw_block, entry_sec, layout_text, readable, timeline

TS = load_settings("text_styles")
PACE = TS.get("pacing")


def _spec(name):
    return text_style_spec(name, TS)


def test_hook_settles_and_is_readable_on_frame_0():
    anim = _spec("clean_box")["animation"]
    runs, kind = timeline(anim, PACE, 4, 20, 60, 30, True, 10, tail_frames=0)  # no exit fade
    assert kind == "settle"
    first = runs[0][0]
    assert first.alpha == 1.0 and first.scale == pytest.approx(anim["first_settle_from"]) and readable(first, 4)
    scales = [st.scale for st, _ in runs]
    assert scales[0] > scales[5] > 1.0 and runs[-1][0].scale == 1.0
    assert all(readable(st, 4) for st, _ in runs)  # never hidden: PQ-3 holds from frame 0
    assert entry_sec(_spec("clean_box"), "Build your own map", 30, True, TS) == 0.0
    # a later layer keeps its own entry
    assert timeline(anim, PACE, 4, 20, 60, 30, False, 10)[1] == anim["in"]


def test_word_pop_has_the_reveal_timing_and_pops_each_word():
    pop = _spec("kinetic_words")
    assert pop["animation"]["in"] == "word_pop"
    reveal = {**pop, "animation": {**pop["animation"], "in": "word_reveal"}}
    text = "Reshape the map, reach the exit"
    for first in (False, True):  # planning mirrors entry_sec: the readable start is the same
        assert entry_sec(pop, text, 30, first, TS) == entry_sec(reveal, text, 30, first, TS)
    runs, kind = timeline(pop["animation"], PACE, 6, len(text), 90, 30, False, 10)
    assert kind == "word_pop"
    sc = [st.last_scale for st, _ in runs if st.words == 2]
    assert sc[0] < 1.0 and max(sc) > 1.0  # grows and overshoots
    runs1, _ = timeline(pop["animation"], PACE, 6, len(text), 90, 30, True, 10)
    assert runs1[0][0].words == 1 and runs1[0][0].last_scale == 1.0  # first word readable on frame 0
    one = timeline(pop["animation"], PACE, 1, 4, 60, 30, True, 10)[1]
    assert one == "settle"


def test_word_pop_draws_the_newest_word_scaled():
    spec = _spec("kinetic_words")
    brand = resolve("conversion", "instagram_reels", None, "9:16").brand
    lay = layout_text("Reshape the map", spec, 1080, 900, False, None, TS)
    big = draw_block(lay, spec, brand, TextState(words=2, last_scale=1.3))
    small = draw_block(lay, spec, brand, TextState(words=2, last_scale=0.6))
    plain = draw_block(lay, spec, brand, TextState(words=2))
    ink = [im.getchannel("A").getbbox() for im in (big, small, plain)]
    assert ink[0] != ink[2] or big.tobytes() != plain.tobytes()
    assert small.tobytes() != plain.tobytes()


def test_tiktok_safe_zone_keeps_text_off_the_right_rail():
    st = resolve("conversion", "tiktok", None, "9:16")
    assert st.safe["side"] >= 0.13 and st.safe["bottom"] >= 0.26
    ig = resolve("conversion", "instagram_reels", None, "9:16")
    assert ig.safe["side"] < st.safe["side"]


TR = "ğ ş ı İ ç ö ü Ğ Ş"


@pytest.mark.parametrize("name", sorted(TS.get("styles")))
def test_every_text_style_draws_turkish_letters_in_one_font(name):
    st = resolve("conversion", "instagram_reels", None, "9:16", {"text_style": name}, language="tr")
    spec = st.text
    assert has_glyphs(spec["font"], TS.get("languages")["alphabet"]["tr"])
    lay = layout_text(TR, spec, 1080, 900, False, None, TS)
    assert not lay.fallback  # the whole video already uses a font with the letters: no headline falls back alone
    img = draw_block(lay, spec, st.brand, TextState())
    assert img.getchannel("A").getbbox() is not None
    if name == "marker_note":  # Permanent Marker has no ğ ş İ: swapped for the whole video, traced
        assert spec["font_swap"]["from"] == "PermanentMarker-Regular.ttf"
        assert any("lacks its letters" in t for t in st.trace)
    en = resolve("conversion", "instagram_reels", None, "9:16", {"text_style": name}, language="en")
    assert "font_swap" not in en.text  # English copy keeps the style's own font


def test_end_card_fonts_have_turkish_letters():
    import json
    from pathlib import Path

    from app.p5_render.style import font_path
    raw = Path(font_path("x")).parent.parent.parent / "settings" / "end_cards.json"
    fonts = set()

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "font" and isinstance(v, str):
                    fonts.add(v)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(json.loads(raw.read_text(encoding="utf-8")))
    assert fonts and all(has_glyphs(f, TS.get("languages")["alphabet"]["tr"]) for f in fonts)


def test_end_card_tagline_keeps_one_statement():
    n = load_settings("end_cards").get("limits")["tagline_max_statements"]
    assert n == 1
    assert first_statements("Reshape the map. Reach the exit.", n) == ("Reshape the map.", True)
    assert first_statements("Haritayı değiştir! Çıkışa ulaş.", n) == ("Haritayı değiştir!", True)
    assert first_statements("Reshape the map to reach the exit", n) == ("Reshape the map to reach the exit", False)
    assert first_statements(None, n) == (None, False)
