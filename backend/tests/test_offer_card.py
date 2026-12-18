"""The production profile's end card: it grows out of the frozen, blurred last frame, lasts 2.2 s or more, shows
the project's verified offer facts (PROJECT.facts) as chips, and its button pops and pulses once (no breathing
loop)."""
from PIL import Image

from app.core.rules import load_settings
from app.p5_render.endcard import Copy, item_states, layout_card, safe_rect
from app.p5_render.service import offer_chips
from app.p5_render.style import profile_end_card, resolve

EC = load_settings("end_cards")
RULE = load_settings("edit_tools").get("profiles")["production"]["end_card"]
OFFER_FACTS = ["Yapışkan tabanıyla gösterge paneline kurulur.", "Türkiye'nin her yerine ücretsiz kargo.",
               "Kapıda ödeme seçeneği var.", "Birden fazla adet alana paket avantajı var."]


def _end(kit=None, overrides=None):
    s = resolve("conversion", "instagram_reels", None, "9:16", kit, overrides=overrides)
    return s, profile_end_card(s.end, RULE, kit, overrides, None, "offer_card")  # as if chosen


def test_offer_chips_come_only_from_verified_facts():
    labels, trace = offer_chips(OFFER_FACTS, EC.get("offer_chips"), "tr")
    assert labels == ["Ücretsiz kargo", "Kapıda ödeme"] and len(trace) == 2
    assert trace[0]["fact"].startswith("türkiye")
    assert offer_chips(["KAPIDA ÖDEME var"], EC.get("offer_chips"), "en")[0] == ["Cash on delivery"]
    assert offer_chips(["Available on Steam for Windows and macOS."], EC.get("offer_chips"), "en")[0] == []
    assert offer_chips(None, EC.get("offer_chips"), "tr")[0] == []


def test_profile_end_card_and_its_priority():
    s, end = _end()
    assert end["variant"] == "offer_card" and end["sec"] == 2.4 and end["sec_min"] == 2.2
    assert end["min_clip_sec"] == 0.3 and end["background"] == "light_plate" and end["lang"] == s.end["lang"]
    assert profile_end_card(s.end, None, None, None) is s.end  # other profiles keep the preset's card
    _, kit_end = _end({"end_card": {"variant": "classic_dark"}})
    assert kit_end["variant"] == "classic_dark"  # the brand kit still wins
    _, ov_end = _end(None, {"end_card_variant": "minimal_gradient"})
    assert ov_end["variant"] == "minimal_gradient"  # and a render override


def test_offer_card_lays_out_product_offer_button_address():
    s, end = _end()
    copy = Copy("Vexora 360° Araç İçi Telefon Tutucu", "Vexora", "Hemen sipariş ver", "Navigasyon göz hizanda.",
                ["vexora.co"], ["Ücretsiz kargo", "Kapıda ödeme"])
    sprites, boxes, fit = layout_card(end, s.brand, (1080, 1920), s.safe, copy, None,
                                      Image.new("RGB", (1080, 1920)))
    assert set(sprites) == {"brand_mark", "tagline", "offer", "cta", "platforms"}  # a value line; no brand line
    order = sorted(boxes, key=lambda k: boxes[k][1])
    assert order == ["brand_mark", "tagline", "offer", "cta", "platforms"] and fit["overflow"] <= 1.0
    x0, y0, x1, y1 = safe_rect((1080, 1920), s.safe)
    assert all(a >= x0 - 1 and b >= y0 - 1 and c <= x1 + 1 and d <= y1 + 1 for a, b, c, d in boxes.values())


def test_button_pops_then_pulses_once():
    anim = EC.get("animations")["pop_pulse"]
    assert anim.get("loop") is None and anim["pulse"]["at"] + anim["pulse"]["sec"] <= RULE["sec_min"]
    names = ["brand_mark", "offer", "cta", "platforms"]
    runs = item_states(names, anim, RULE["sec"], 30, (1080, 1920))
    frames = [st for st, n in runs for _ in range(n)]
    cta = [f[names.index("cta")][3] for f in frames]
    t_pulse = int(anim["pulse"]["at"] * 30)
    assert max(cta[t_pulse:]) > 1.03 and abs(cta[-1] - 1.0) < 1e-3  # one pulse, then still


# ----------------------------------------------------------------------------- end card on a bar
def test_end_card_snaps_to_a_bar_within_its_window():
    from app.core.rules import load_settings
    from app.p5_render.style import snap_card

    rule = load_settings("edit_tools").get("profiles")["production"]["end_card"]
    ec = {"sec_min": rule["sec_min"], "min_clip_sec": rule["min_clip_sec"], "beat_snap": rule["beat_snap"]}
    # planned 20.0 - 2.4 = 17.6; a downbeat at 17.5 gives a 2.5 s card
    sec, rec = snap_card(20.0, 2.4, 15.0, ec, [17.45, 17.7], [17.5, 19.5])
    assert sec == 2.5 and rec["on"] == "downbeat" and rec["start"] == 17.5
    sec, rec = snap_card(20.0, 2.4, 15.0, ec, [17.7], [16.0])  # no bar in 2.2-2.6 s: the nearest beat
    assert sec == 2.3 and rec["on"] == "beat"
    sec, rec = snap_card(20.0, 2.4, 15.0, ec, [16.0], [])  # nothing fits: planned length, with the reason
    assert sec == 2.4 and rec["on"] is None and "no downbeat" in rec["why"]
    sec, rec = snap_card(20.0, 2.4, 17.3, ec, [], [17.5])  # 17.5 leaves 0.2 s of the shot < min_clip_sec
    assert sec == 2.4 and rec["on"] is None
    assert snap_card(20.0, 2.4, 15.0, {"min_clip_sec": 0.3}, [], [17.5]) == (2.4, None)  # profile without snap


# ----------------------------------------------------------------------------- readable offer card
def test_offer_card_chips_readable_name_capped_value_line():
    from PIL import Image as _I

    from app.core.rules import load_settings
    from app.p5_render.endcard import Copy, build_sprites, chips_sprite

    ecfg = load_settings("end_cards")
    comps = ecfg.get("components")
    assert ecfg.get("variants")["offer_card"]["components"]["tagline"] is True
    assert "tagline" in ecfg.get("layouts")["offer_stack"]["portrait"]["groups"][0]["items"]
    floor = int(comps["offer"]["min_text_share"] * 1080)
    assert floor >= 39  # 40 px at 1080 w (int of 39.96)
    # a narrow column: the chips wrap into rows at the floor instead of shrinking under it
    img = chips_sprite(["Ücretsiz kargo", "Kapıda ödeme"], comps["offer"], (255, 255, 255, 255), 60, 500,
                       None, floor)
    assert img.info["font_px"] == floor and img.info["rows"] == 2 and img.width <= 500 + 20
    wide = chips_sprite(["Ücretsiz kargo", "Kapıda ödeme"], comps["offer"], (255, 255, 255, 255), 52, 900, None, floor)
    assert wide.info["rows"] == 1 and wide.info["font_px"] >= floor
    end = {"components": {"brand_mark": True, "tagline": True, "offer": True}, "item_scale": {}}
    copy = Copy("Vexora 360° Araç İçi Telefon Tutucu", "Vexora", None, "Navigasyon göz hizanda.", [],
                ["Ücretsiz kargo", "Kapıda ödeme"], short="Vexora")
    sp = build_sprites(end, comps, ecfg.get("cta_styles"), {}, (1080, 1920), {"brand_mark": 907}, copy, None, None,
                       None, {}, 0.877)
    bm = sp["brand_mark"].info
    assert bm["name_shown"] == "Vexora" and "lines" in bm["why"]  # three lines of the full name: the short one
    assert bm["font_px"] <= int(comps["brand_mark"]["max_text_share"] * 1080)
    assert "tagline" in sp and sp["offer"].info["font_px"] >= floor
    assert isinstance(sp["offer"], _I.Image)
