"""The end-card family (six distinct looks) and its deterministic selection.

Golden checks per design x format (9:16, 1:1, 16:9) x copy (two brands) x backdrop (white = worst case for light
text, dark): boxes inside the safe zone, the CTA at least 40 px on a 1080 short side, and WCAG 2.1 SC 1.4.3 contrast
of every text against what lies under it (large text >= 24 px: 3:1, else 4.5:1)."""
import pytest
from PIL import Image

from app.core.rules import load_settings
from app.p5_render import qa
from app.p5_render.endcard import Copy, card_plate, component_cfg, layout_card, safe_rect
from app.p5_render.endcard_style import choose_end_card
from app.p5_render.overlays import rgba
from app.p5_render.style import profile_end_card, resolve

EC = load_settings("end_cards")
SEL = EC.get("selection")
VARIANTS = EC.get("variants")
FAMILY = SEL["family"]
RULE = load_settings("edit_tools").get("profiles")["production"]["end_card"]
FORMATS = {"9:16": (1080, 1920), "1:1": (1080, 1080), "16:9": (1920, 1080)}
KITS = {
    "vexora": ({"end_card": {"tagline": "Navigasyon göz hizana yakın.", "platforms": ["vexora.co"]},
                "primary_color": "#18D27A", "on_primary_color": "#0B1410", "secondary_color": "#12171C"}, "tr",
               Copy("Vexora 360° Araç İçi Telefon Tutucu", "Vexora", "Hemen sipariş ver",
                    "Navigasyon göz hizana yakın.", ["vexora.co"], ["Ücretsiz kargo", "Kapıda ödeme"], short="Vexora")),
    "hexlon": ({"end_card": {"tagline": "Reshape the map. Reach the exit."}, "primary_color": "#E8B33A",
                "on_primary_color": "#1A1208"}, "en",
               Copy("Hexlon", "Orba Games", "Try the demo on Steam", "Reshape the map.", ["PC"], [])),
}


def _lum(c) -> float:
    def ch(v):
        v = v / 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * ch(c[0]) + 0.7152 * ch(c[1]) + 0.0722 * ch(c[2])


def _ratio(a, b) -> float:
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _over(fg: tuple, bg: tuple) -> tuple:
    a = fg[3] / 255 if len(fg) > 3 else 1.0
    return tuple(fg[i] * a + bg[i] * (1 - a) for i in range(3))


def _worst_under(plate: Image.Image, box) -> tuple:
    """The lightest and darkest mean colour of the box's quarters (what the text may sit on)."""
    x0, y0, x1, y1 = (max(0, int(v)) for v in box)
    w, h = max(2, x1 - x0), max(2, y1 - y0)
    cells = []
    for i in range(2):
        for j in range(2):
            crop = plate.crop((x0 + i * w // 2, y0 + j * h // 2, x0 + (i + 1) * w // 2, y0 + (j + 1) * h // 2))
            px = crop.convert("RGB").resize((1, 1), Image.BOX).getpixel((0, 0))
            cells.append(px)
    return min(cells, key=_lum), max(cells, key=_lum)


def _card(name: str, project: str, fmt: str):
    kit, lang, copy = KITS[project]
    W, H = FORMATS[fmt]
    st = resolve("conversion", "instagram_reels", None, fmt, kit, language=lang)
    end = profile_end_card(st.end, RULE, kit, None, None, name)
    end = {**end, "cta_loop": EC.get("animations")[end["animation"]].get("loop")}
    return st, end, copy, (W, H)


CASES = [(n, p, f) for n in FAMILY for p in KITS for f in FORMATS
         if not (n == "offer_card" and p == "hexlon")]  # offer_card needs offers (selection requires)


@pytest.mark.parametrize("name,project,fmt", CASES)
def test_every_design_fits_its_safe_zone_with_a_40px_cta(name, project, fmt):
    st, end, copy, canvas = _card(name, project, fmt)
    backdrop = Image.new("RGB", (540, 960), (200, 205, 210))
    sprites, boxes, fit = layout_card(end, st.brand, canvas, st.safe, copy, None, backdrop, EC)
    x0, y0, x1, y1 = safe_rect(canvas, st.safe)
    for k, b in boxes.items():
        if k == "cta_glow":
            continue
        assert b[0] >= x0 - 2 and b[1] >= y0 - 2 and b[2] <= x1 + 2 and b[3] <= y1 + 2, (k, b, (x0, y0, x1, y1))
    assert fit["overflow"] <= 1.0 + 1e-3 or fit["scale"] <= EC.get("limits")["min_scale"] + 1e-3
    assert {"cta", "brand_mark"} <= set(sprites) and (copy.offers == [] or "offer" in sprites
                                                         or not end["components"].get("offer"))
    assert sprites["cta"].info["font_px"] >= 40 * min(canvas) / 1080 - 0.5, sprites["cta"].info["font_px"]
    rep = {"editing": {"style": {"safe_zone": st.safe},
                       "end_card": {"variant": name, "boxes": boxes, "chip_px": {
                           k: sprites[k].info.get("font_px") for k in ("offer", "platforms") if k in sprites},
                           "text_px": {k: sp.info.get("font_px") for k, sp in sprites.items()
                                       if sp.info.get("font_px")}}}}
    chk = qa.ec_layout(rep, canvas, load_settings("qa").get("ec_layout"), EC.get("components"))
    assert chk["pass"] is True, chk


@pytest.mark.parametrize("name,project,fmt", [c for c in CASES if c[2] == "9:16"] + [
    (n, "vexora", f) for n in ("product_hero", "bold_type", "key_art") for f in ("1:1", "16:9")])
@pytest.mark.parametrize("shade", [(255, 255, 255), (12, 12, 14)])
def test_every_text_is_readable_on_light_and_dark_footage(name, project, fmt, shade):
    st, end, copy, canvas = _card(name, project, fmt)
    backdrop = Image.new("RGB", (540, 960), shade)
    sprites, boxes, _ = layout_card(end, st.brand, canvas, st.safe, copy, None, backdrop, EC)
    plate = card_plate(end, st.brand, canvas, backdrop, boxes, None, EC)
    ccfg = component_cfg(end, EC.get("components"))  # the design's faces and colours
    cols = end.get("colors") or {}
    tcol = cols.get("text")
    bad = []
    for k in ("brand_mark", "tagline"):
        if k not in sprites:
            continue
        fg = rgba(tcol or ccfg[k]["color"], ccfg[k].get("alpha", 1.0), st.brand)
        px = sprites[k].info.get("font_px") or 99
        need = 3.0 if px >= 24 else 4.5
        for under in _worst_under(plate, boxes[k]):
            shown = _over(fg, under)  # a translucent line is seen blended over what lies under it
            if _ratio(shown, under) < need:
                bad.append((k, round(_ratio(shown, under), 2), need))
    st_cta = EC.get("cta_styles")[end["cta_style"]]
    fill = rgba(cols.get("cta_fill") or ccfg["cta"]["fill"], 1.0, st.brand)
    if st_cta["filled"]:
        r = _ratio(rgba(cols.get("cta_text") or ccfg["cta"]["text_color"], 1.0, st.brand), fill)
        if r < 4.5:
            bad.append(("cta", round(r, 2), 4.5))
    else:
        for under in _worst_under(plate, boxes["cta"]):
            if _ratio(fill, under) < 3.0:
                bad.append(("cta outline", round(_ratio(fill, under), 2), 3.0))
    for k in ("offer", "platforms"):
        if k not in sprites:
            continue
        c = ccfg[k]
        text = rgba(cols.get("chip_text") or tcol or c["color"], 1.0, st.brand)
        if c.get("alpha", 1.0) < 1.0:  # a translucent line of text: blended over what lies under it
            text = None
        chip = rgba(cols.get("chip_fill") or c["fill"], cols.get("chip_fill_alpha", c["fill_alpha"]), st.brand)
        for under in _worst_under(plate, boxes[k]):
            back = _over(chip, under)
            fg = text or _over(rgba(cols.get("chip_text") or tcol or c["color"], c["alpha"], st.brand), back)
            if _ratio(fg, back) < 4.5:
                bad.append((k, round(_ratio(fg, back), 2), 4.5))
    assert not bad, bad


def test_a_physical_product_gets_the_product_hero_and_a_game_the_key_art():
    product = choose_end_card(SEL, VARIANTS, "purchase", "conversion", True)
    assert (product["vertical"], product["primary"], product["secondary"], product["chosen"]) == (
        "product", "product_hero", "offer_card", "product_hero")
    assert set(product["eligible"]) == set(FAMILY)  # every design draws the offers (minimal as one line)
    assert "ties keep the primary" in product["reason"]
    game = choose_end_card(SEL, VARIANTS, "install", "awareness", False)
    assert (game["vertical"], game["primary"], game["secondary"], game["chosen"]) == (
        "game_app", "key_art", "bold_type", "key_art")
    assert "offer_card" not in game["eligible"]  # needs an offer
    assert choose_end_card(SEL, VARIANTS, "install", "sharing", False)["chosen"] == "bold_type"  # Tellis et al.
    assert choose_end_card(SEL, VARIANTS, "install", "conversion", False)["chosen"] == "key_art"


def test_a_project_uses_at_most_two_designs_and_the_choice_is_deterministic():
    for conv, offers in (("purchase", True), ("purchase", False), ("install", False), (None, False)):
        seen = {choose_end_card(SEL, VARIANTS, conv, g, offers)["chosen"]
                for g in ("conversion", "awareness", "sharing", "skippable", None)}
        first = choose_end_card(SEL, VARIANTS, conv, "conversion", offers)
        assert seen <= {first["primary"], first["secondary"]} and len(seen) <= 2
        assert choose_end_card(SEL, VARIANTS, conv, "conversion", offers) == first


def test_a_brand_kit_pin_wins_and_auto_keeps_the_timing():
    pin = choose_end_card(SEL, VARIANTS, "purchase", "conversion", True, pinned="clean_minimal")
    assert (pin["chosen"], pin["secondary"], pin["pinned"]) == ("clean_minimal", None, "clean_minimal")
    assert RULE["variant"] == "auto"
    st = resolve("conversion", "instagram_reels", None, "9:16", {})
    chosen = profile_end_card(st.end, RULE, {}, None, None, "key_art")
    preset = profile_end_card(st.end, RULE, {}, None)  # the planning mirror: no choice, the preset's design
    assert chosen["variant"] == "key_art" and preset["variant"] == st.end["variant"]
    for k in ("sec", "sec_min", "min_clip_sec", "beat_snap"):
        assert chosen[k] == preset[k] == (RULE[k] if k in RULE else chosen[k])
    kit = profile_end_card(st.end, RULE, {"end_card": {"variant": "bold_type"}}, None, None, "key_art")
    assert kit["variant"] == "bold_type"  # the brand kit's end_card.variant still wins in end_card_spec
    assert chosen["cta_style"] == "wide" and kit["line_chars"] == {"tagline": 10}  # variant cta_style, line_chars
    assert chosen["type"]["brand_mark"]["font"] == "Anton-Regular.ttf" and chosen["platform_row"]["store_from_cta"]


def test_every_family_design_is_known_and_distinct():
    for n in FAMILY:
        v = VARIANTS[n]
        assert v["layout"] in EC.get("layouts") and v["background"] in EC.get("backgrounds")
        assert v["animation"] in EC.get("animations")
    looks = {(VARIANTS[n]["layout"], VARIANTS[n]["background"], VARIANTS[n]["animation"]) for n in FAMILY}
    assert len(looks) == len(FAMILY) and len({VARIANTS[n]["layout"] for n in FAMILY}) == len(FAMILY)


def test_ec1_flags_a_small_cta_a_box_outside_the_zone_and_old_reports():
    safe = {"side": 0.1, "top": 0.1, "bottom": 0.1}
    good = {"editing": {"style": {"safe_zone": safe}, "end_card": {
        "boxes": {"cta": [200, 1000, 880, 1150]}, "text_px": {"cta": 60}, "chip_px": {"offer": 45}}}}
    cfg, comps = load_settings("qa").get("ec_layout"), EC.get("components")
    assert qa.ec_layout(good, (1080, 1920), cfg, comps)["pass"] is True
    small = {"editing": {**good["editing"], "end_card": {**good["editing"]["end_card"], "text_px": {"cta": 30}}}}
    assert qa.ec_layout(small, (1080, 1920), cfg, comps)["pass"] is False
    outside = {"editing": {**good["editing"], "end_card": {**good["editing"]["end_card"],
                                                           "boxes": {"cta": [20, 1000, 880, 1150]}}}}
    assert qa.ec_layout(outside, (1080, 1920), cfg, comps)["pass"] is False
    old = {"editing": {"end_card": {"boxes": {"cta": [1, 2, 3, 4]}}}}
    res = qa.ec_layout(old, (1080, 1920), cfg, comps)
    assert res["pass"] is None and res["missing"] and "EC-1" not in load_settings("qa").get(
        "naturalness")["release"]["missing_blocks"]
    assert qa.ec_layout({"editing": {}}, (1080, 1920), cfg, comps)["pass"] is None


def test_planning_timing_is_the_same_for_every_design():
    """Planning mirrors profile_end_card with no chosen design (service.profile_end) and reads only these five
    values; every design of the family must leave them as the preset + profile give them."""
    keys = ("enabled", "sec", "sec_min", "min_clip_sec", "beat_snap")
    for goal in ("conversion", "awareness", "sharing"):
        st = resolve(goal, "instagram_reels", None, "9:16", {})
        mirror = profile_end_card(st.end, RULE, {}, None)
        for name in FAMILY:
            got = profile_end_card(st.end, RULE, {}, None, None, name)
            assert {k: got.get(k) for k in keys} == {k: mirror.get(k) for k in keys}, name
    for name in FAMILY:  # no design carries its own timing in end_cards.json (planning mirrors it)
        assert not {"sec", "sec_min", "min_clip_sec", "beat_snap"} & set(VARIANTS[name]), name


def test_the_six_looks_differ_in_plate_type_and_button():
    """No two designs share layout, background, CTA shape or title face; one light plate, one brand fill,
    two crisp-frame plates."""
    looks = {}
    for n in FAMILY:
        v = VARIANTS[n]
        face = ((v.get("type") or {}).get("brand_mark") or {}).get("font", EC.get("components")["brand_mark"]["font"])
        looks[n] = (v["layout"], v["background"], v["cta_style"], face)
    for i in range(4):
        assert len({lk[i] for lk in looks.values()}) >= (6 if i < 2 else 5), [lk[i] for lk in looks.values()]
    bgs = EC.get("backgrounds")
    frames = [n for n in FAMILY if any(ly["type"] == "frame" for ly in bgs[VARIANTS[n]["background"]]["layers"])]
    assert set(frames) == {"product_hero", "split_panel"} and bgs["key_art_plate"]["reward"]["blur_share"] == 0.0
    assert bgs["light_plate"]["layers"][0]["color"] == "#ECE8DE"
    assert VARIANTS["offer_card"]["colors"]["text"] == "#14171C"


def test_the_hero_frame_is_crisp_above_the_copy_band():
    st, end, copy, canvas = _card("product_hero", "vexora", "9:16")
    backdrop = Image.new("RGB", (540, 960), (200, 30, 30))
    _, boxes, _ = layout_card(end, st.brand, canvas, st.safe, copy, None, backdrop, EC)
    plate = card_plate(end, st.brand, canvas, backdrop, boxes, None, EC).convert("RGB")
    top = min(b[1] for k, b in boxes.items() if k != "cta_glow")
    assert plate.getpixel((540, int(top * 0.5))) == (200, 30, 30)  # the frame itself, not blurred or darkened
    assert plate.getpixel((540, top + 4)) == (0x12, 0x17, 0x1C)  # the band in the brand's dark colour
    assert top / canvas[1] > 0.38  # the hero takes the canvas above the band


def test_the_store_row_names_the_cta_store_and_the_brief_devices():
    from app.p5_render.endcard import platform_label
    from app.p5_render.service import platforms_of
    st, end, _, _ = _card("key_art", "hexlon", "9:16")
    plats, src = platforms_of(end, "Try the demo on Steam", EC, "A puzzle game for PC and Mac players")
    assert plats == ["Steam", "PC", "Mac"] and "store row" in src
    row = component_cfg(end, EC.get("components"))["platforms"]
    assert platform_label({**end, "lang": "en"}, row, plats) == ["AVAILABLE ON  STEAM · PC · MAC"]
    assert platform_label({**end, "lang": "tr"}, row, ["vexora.co"]) == ["vexora.co"]  # an address: as written
    other = profile_end_card(st.end, RULE, {}, None, None, "split_panel")
    assert platforms_of(other, "Try the demo on Steam", EC, "for PC and Mac")[0] == ["PC · Mac"]  # other designs


def test_a_face_without_turkish_letters_falls_back_to_the_base_face():
    from app.p5_render.endcard import face_for
    base = EC.get("components")["tagline"]
    assert face_for({**base, "font": "PermanentMarker-Regular.ttf"}, base, "Navigasyon göz hizana yakın. İŞ")[0] \
        == base["font"]
    assert face_for({**base, "font": "BebasNeue-Regular.ttf"}, base, "NAVİGASYON GÖZ HİZANA YAKIN.")[0] \
        == "BebasNeue-Regular.ttf"
