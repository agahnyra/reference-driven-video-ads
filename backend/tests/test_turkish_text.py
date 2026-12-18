"""Turkish on-screen text (BRIEF.language): every font a text path can use draws the Turkish letters (or the
text style falls back to one that does), casing follows the language (i → İ, ı → I), emphasis skips Turkish function
words, long Turkish words fit the box, and the F6 claim check matches Turkish terms with their suffixes."""
from __future__ import annotations

import pytest

from app.core.rules import load_settings
from app.p5_render.overlays import apply_case, has_glyphs, language_of, lower_for, upper_for
from app.p5_render.style import resolve
from app.p5_render.textstyle import layout_text, split_emphasis
from app.p8_visual.frames import claim_hits, claim_terms_by_language, headline_errors

TR = "çğıİöşüÇĞÖŞÜ"
TCFG = load_settings("text_styles")
ECFG = load_settings("end_cards")
STYLES = list(TCFG.get("styles"))
LONG = "Yükseltebileceğiniz krallığınızı genişletmeye hazır mısınız?"


def _fonts_of_end_cards() -> set[str]:
    return {c["font"] for c in ECFG.get("components").values() if isinstance(c, dict) and c.get("font")}


def test_glyph_detection_sees_a_missing_letter():
    """has_glyphs compares each letter with the font's .notdef box: Permanent Marker has no ğ, ş or İ."""
    assert not has_glyphs("PermanentMarker-Regular.ttf", "şğİ")
    assert has_glyphs("PermanentMarker-Regular.ttf", "Play now")


@pytest.mark.parametrize("name", sorted(_fonts_of_end_cards() | {TCFG.get("placement")["fallback_font"],
                                                                   "Montserrat-ExtraBold.ttf"}))
def test_end_card_callout_and_fallback_fonts_draw_turkish(name):
    """End card components, the callout label font (Montserrat ExtraBold) and the text fallback font."""
    assert has_glyphs(name, TR), name


def test_subtitle_font_family_draws_turkish():
    fam = load_settings("audio").get("subtitles")["font"]
    files = [f for f in ("Montserrat-Bold.ttf", "Montserrat-ExtraBold.ttf", "Montserrat-Black.ttf",
                         "Montserrat-SemiBold.ttf") if f.startswith(fam)]
    assert files and all(has_glyphs(f, TR) for f in files)


@pytest.mark.parametrize("style", STYLES)
def test_every_text_style_draws_turkish_and_fits_long_words(style):
    st = resolve("conversion", "instagram_reels", None, "9:16", {}, overrides={"text_style": style}, language="tr")
    W, H = 1080, 1920
    max_w = W - 2 * int(st.safe["side"] * W)
    for text in ("Çağ Işığı: ÇĞİÖŞÜ çğıiöşü", LONG):
        lay = layout_text(text, st.text, min(W, H), max_w, True, "Hexlon", TCFG)
        shown = " ".join(w.text for w in lay.words)
        assert has_glyphs(lay.font_name, shown), (style, lay.font_name)  # no tofu: the font or its fallback
        assert lay.fallback == (not has_glyphs(st.text["font"], shown))
        assert lay.block_w <= max_w + 1, (style, lay.block_w, max_w)  # long words: no line wider than the box
        assert all(w.text for w in lay.words)
    if st.text["case"] == "upper":  # the long word stays whole (never split mid-word), upper-cased the Turkish way
        lay = layout_text(LONG, st.text, min(W, H), max_w, True, "Hexlon", TCFG)
        assert lay.words[0].text == "YÜKSELTEBİLECEĞİNİZ"


def test_casing_follows_the_language():
    assert upper_for("istanbul ılık", "tr") == "İSTANBUL ILIK"
    assert upper_for("istanbul ılık", "en") == "ISTANBUL ILIK"  # English: i → I
    assert lower_for("IŞIK İZMİR", "tr") == "ışık izmir"
    assert lower_for("IŞIK", "en") == "işik"
    assert apply_case("şimdi indir", "upper", "tr") == "ŞİMDİ İNDİR"
    assert apply_case("şimdi indir", None, "tr") == "şimdi indir"
    assert apply_case("Play now", "upper") == "PLAY NOW"  # no language: the default (en), as before
    assert language_of("de") == "en" and language_of(None) == "en" and language_of("tr") == "tr"


def test_style_carries_the_brief_language():
    st = resolve("conversion", "instagram_reels", None, "9:16", {}, language="tr")
    assert st.language == "tr" and st.text["lang"] == "tr" and st.end["lang"] == "tr"
    assert "brief → language:tr" in st.trace and st.as_dict()["language"] == "tr"
    en = resolve("conversion", "instagram_reels", None, "9:16", {})
    assert en.language == "en" and en.text["lang"] == "en" and not any("language" in t for t in en.trace)
    de = resolve("conversion", "instagram_reels", None, "9:16", {}, language="de")
    assert de.language == "en" and any("unsupported" in t for t in de.trace)


def test_emphasis_skips_turkish_function_words_and_matches_the_product_in_capitals():
    rule = TCFG.get("emphasis_rule")
    stop = TCFG.get("languages")["stopwords"]["tr"]
    words, emph = split_emphasis("Şimdi oyna", rule, None, "tr", stop)
    assert [words[i] for i in emph] == ["oyna"]  # 'şimdi' is a function word
    words, emph = split_emphasis("Yeni İZMİR haritası", rule, "İzmir", "tr", stop)
    assert emph == {1}  # İZMİR is the product İzmir under Turkish lower-casing


def test_turkish_claim_terms_match_with_suffixes_english_whole_words():
    terms = {"en": ["cure", "guaranteed"], "tr": ["kalıcı", "garanti"]}
    match = {"en": "word", "tr": "stem"}
    assert claim_hits("Etkisi kalıcıdır", terms, match) == ["kalıcı"]
    assert claim_hits("GARANTİLİ eğlence", terms, match) == ["garanti"]
    assert claim_hits("A secure base", terms, match) == []  # English stays whole-word
    assert claim_hits("Guaranteed fun, kalıcı etki", terms, match) == ["guaranteed", "kalıcı"]
    assert claim_terms_by_language(["cure"]) == {"en": ["cure"]}  # the list form of selection.json (English)
    cfg = load_settings("visual").get("headline")
    assert any("claim" in e for e in headline_errors("Kalıcı başarı", cfg, terms))
    assert load_settings("visual").get("claim_match")["tr"] == "stem"


def test_product_and_brand_names_keep_their_own_casing():
    """Product and brand names upper-case the English way (no dotted İ); a suffix after the apostrophe is Turkish."""
    assert upper_for("Hexlon'i şimdi indir", "tr", ["Hexlon"]) == "HEXLON'İ ŞİMDİ İNDİR"
    assert upper_for("hexlon ile kazan", "tr", ["Hexlon"]) == "HEXLON İLE KAZAN"  # matched without case
    assert upper_for("Hex Kingdom indir", "tr", ["Hex Kingdom"]) == "HEX KINGDOM İNDİR"  # every word of a name
    assert upper_for("Hexlon'i şimdi indir", "tr") == "HEXLON'İ ŞİMDİ İNDİR"  # without names: all Turkish
    assert apply_case("Hexlon'i indir", "upper", "tr", ["Hexlon"]) == "HEXLON'İ İNDİR"
    pn = TCFG.get("languages")["protected_names"]
    assert pn["case_rule"] == "en" and "brief.product_name" in pn["sources"]


def test_names_reach_the_text_style_and_the_end_card():
    from types import SimpleNamespace

    from app.p5_render.style import case_names

    brief = SimpleNamespace(product_name="Hexlon", brand_name="Orba Games")
    assert case_names(brief, SimpleNamespace(name="Hexlon")) == ["Hexlon", "Orba Games"]  # in order, no repeat
    assert case_names(SimpleNamespace(product_name=" ", brand_name=None), None) == []
    st = resolve("conversion", "instagram_reels", None, "9:16", {}, overrides={"text_style": "bold_outline"},
                 language="tr", names=case_names(brief))
    assert st.text["keep_case"] == ["Hexlon", "Orba Games"] and st.end["keep_case"] == st.text["keep_case"]
    lay = layout_text("Hexlon'i şimdi indir", st.text, 1080, 900, True, "Hexlon", TCFG)
    assert [w.text for w in lay.words] == ["HEXLON'İ", "ŞİMDİ", "İNDİR"]
