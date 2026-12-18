"""One text system per ad in the production profile (G6). One font family
and one entry (a pop with a small overshoot, 4-5 frames), one highlighted word, a round number chip for numbered
steps, the text on its spoken word and out 0.1 s before the next cut, burned captions all or none."""
from types import SimpleNamespace

from PIL import Image

from app.core.rules import load_settings
from app.p5_render.anim import frames_of
from app.p5_render.edit_tools import SlotCtx, Treatment, resolve_edit
from app.p5_render.service import one_text_system, spoken_word, text_system_of
from app.p5_render.style import resolve, text_style_spec
from app.p5_render.textstyle import chip_sprite, layout_text, text_layer

ECFG = load_settings("edit_tools")
TCFG = load_settings("text_styles")
TSYS = text_system_of(ECFG, "production")
FORMATS = {k: tuple(v) for k, v in load_settings("render").get("formats").items()}


def test_other_profiles_keep_their_own_text_rules():
    assert text_system_of(ECFG, "punchy") is None


def test_pop_entry_is_four_to_five_frames_with_a_small_overshoot():
    spec = text_style_spec("production_pop")
    a = spec["animation"]
    assert a["in"] == "pop" and 4 <= frames_of(a["in_sec"], 30) <= 5
    assert a["overshoot"] < TCFG.get("style_defaults")["animation"]["overshoot"]
    assert spec["font"] == TCFG.get("style_defaults")["font"]


def test_one_text_system_rewrites_every_headline():
    ss = [SlotCtx(900 + i, r, False, None if i == 3 else "scene_change", 2.0, True, False)
          for i, r in enumerate(["hook", "feature", "usage", "closing"])]
    dec = {"slots": {"901": {"source": "model", "treatments": [
        {"tool": "headline", "params": {"style": "comic_burst", "entry": "slam"}, "purpose": "reveal"}]}}}
    ep = resolve_edit(ss, "conversion", dec, overrides={"edit_profile": "production"})
    one_text_system(ep, TSYS)
    heads = [t for ts in ep.slots for t in ts if t.tool == "headline"]
    assert heads and {(t.params["style"], t.params["entry"]) for t in heads} == {("production_pop", "style")}
    assert any("one text system" in n for t in heads for n in t.notes)


def test_one_text_system_off_without_the_profile_rule():
    ep = SimpleNamespace(slots=[[Treatment("headline", {"style": "comic_burst", "entry": "slam"}, "model")]])
    one_text_system(ep, None)
    assert ep.slots[0][0].params["style"] == "comic_burst"


WORDS = [["Park", 4.98, 5.2], ["numaranı", 5.2, 5.6], ["diz,", 5.6, 5.9], ["bandını", 6.1, 6.4], ["sök,", 6.4, 6.7],
         ["İKİ:", 8.8, 9.0], ["kollar", 9.0, 9.3]]


def test_text_starts_on_its_spoken_word():
    r = spoken_word("Bandı sök", WORDS, 6.05, 7.15, TSYS["on_word"])
    assert r["start"] == 6.1 and r["word"] == "bandını"  # a suffix does not stop the match
    r2 = spoken_word("*Kollar* kavrar", WORDS, 8.8, 9.9, TSYS["on_word"])
    assert r2["start"] == 9.0
    assert spoken_word("Park numaranı diz", WORDS, 4.95, 6.05, TSYS["on_word"])["start"] == 4.98
    assert spoken_word("Panele bastır", WORDS, 7.15, 8.8, TSYS["on_word"]) is None  # not spoken in this slot
    assert spoken_word("Bandı sök", WORDS, 7.15, 8.8, TSYS["on_word"]) is None  # spoken in an earlier slot


def test_one_highlighted_word_even_for_a_product_name():
    spec = {**text_style_spec("production_pop"), "lang": "tr"}
    lay = layout_text("Vexora Tutucu hazır", spec, 1080, 900, True, "Vexora Tutucu", TCFG)
    assert sum(1 for w in lay.words if w.emph) == 1


def test_number_chip_is_round_and_enters_with_the_text(tmp_path):
    W, H = FORMATS["9:16"]
    st = resolve("conversion", "instagram_reels", None, "9:16", overrides={"text_style": "production_pop"})
    spr = chip_sprite("2", 90, TCFG.get("number_chip"), st.brand)
    w, h = spr.size
    assert spr.getpixel((0, 0))[3] < 60 and spr.getpixel((w // 2, h // 2))[3] == 255  # round: corners clear
    seq, info = text_layer("Bandı sök", {**st.text, "lang": "tr"}, st.brand, (W, H), st.safe, None, True, "Vexora",
                           0.0, 1.0, False, 30, tmp_path / "t", "t", chip="2")
    ch = info["chip"]
    assert ch["label"] == "2" and ch["diameter_px"] > info["font_px"]
    x0, y0, x1, y1 = info["block"]
    assert ch["center"][0] < x0 or ch["center"][1] < y0  # left of the first line or above the block
    at = (ch["center"][0] - seq.x, ch["center"][1] - seq.y)
    assert max(Image.open(f).getpixel(at)[3] for f in tmp_path.glob("t/*.png")) > 200  # drawn on the layer
    _, none = text_layer("Bandı sök", {**st.text, "lang": "tr"}, st.brand, (W, H), st.safe, None, True, "Vexora",
                         0.0, 1.0, False, 30, tmp_path / "u", "u")
    assert none["chip"] is None


def test_a_step_slot_without_its_headline_keeps_its_chip_alone(tmp_path):
    """The chip alone, where it sits next to the reference headline; no headline is drawn."""
    W, H = FORMATS["9:16"]
    st = resolve("conversion", "instagram_reels", None, "9:16", overrides={"text_style": "production_pop"})
    spec = {**st.text, "lang": "tr"}
    seq, info = text_layer("Bandı sök", spec, st.brand, (W, H), st.safe, None, True, "Vexora", 0.0, 1.0, False, 30,
                           tmp_path / "c", "c", chip="2", chip_only=True)
    full_seq, full = text_layer("Bandı sök", spec, st.brand, (W, H), st.safe, None, True, "Vexora", 0.0, 1.0, False,
                                30, tmp_path / "f", "f", chip="2")
    assert info["chip"] == full["chip"]  # same chip, same place
    ch = info["chip"]
    frames = [Image.open(f) for f in sorted(tmp_path.glob("c/*.png"))]
    at = (ch["center"][0] - seq.x, ch["center"][1] - seq.y)
    assert max(f.getpixel(at)[3] for f in frames) > 200  # the chip is drawn
    x0, y0, x1, y1 = info["block"]
    mid = ((x0 + x1) // 2 - seq.x, (y0 + y1) // 2 - seq.y)
    if 0 <= mid[0] < frames[0].width and 0 <= mid[1] < frames[0].height:
        assert max(f.getpixel(mid)[3] for f in frames) == 0  # the headline is not

    def ink(fs):
        return max(sum(f.getchannel("A").histogram()[1:]) for f in fs)

    assert ink(frames) < ink([Image.open(f) for f in tmp_path.glob("f/*.png")]) / 2


def test_text_follows_the_voice_across_the_cut():
    """A headline starts on its spoken keyword, not on the cut that comes 0.3-1.4 s earlier.

    It starts on the word, or up to 0.2 s before it, when the reading time fits before the room end. The room
    includes the next text-less slot."""
    from app.p5_render.service import on_word_start

    ow = TSYS["on_word"]
    assert ow["max_lead_sec"] == 0.2 and ow["carry_cut"] is True
    # keyword "dönüyor" at 4.39, the slot ends at 4.434; the carry into the next slot runs to 5.80
    assert on_word_start(4.39, 2.967, 4.434, 1.0, ow)[0] is None  # no carry: starts on the cut
    assert on_word_start(4.39, 2.967, 5.80, 1.0, ow) == (4.39, "on the word")
    # keyword "sıra" at 16.76 before the end card at 17.60: 0.83 s of reading is 0.29 s short, more than the lead,
    # so planning must pick a headline whose keyword comes earlier; a 0.7 s text is 0.16 s short: 0.16 s early
    assert on_word_start(16.76, 16.5, 17.6, 0.83, ow)[0] is None
    at, why = on_word_start(16.76, 16.5, 17.6, 0.7, ow)
    assert at == 16.6 and "before the word" in why
    at, why = on_word_start(17.0, 16.5, 17.6, 0.83, ow)  # 0.53 s short: more than the lead
    assert at is None and "starts on the cut" in why
    assert on_word_start(16.6, 16.55, 17.4, 0.83, ow)[0] is None  # the lead would start before the cut


def test_a_carried_text_keeps_its_reading_time_after_the_exit():
    """The hold covers the exit (0.1 s) and the fade tail it loses, so the trimmed text still shows its reading time.

    Without it, "Her açıya döner" showed for 0.80 of its 1.00 s."""
    from app.core.rules import load_settings
    from app.p5_render.service import exit_sec_of, headline_hold, reading_sec, text_spec_of

    rt = load_settings("text_styles").get("reading_time")
    spec = text_spec_of({}, {"style": TSYS["style"], "entry": TSYS["entry"]}, "tr", [])
    ex = exit_sec_of(spec, TSYS, True)
    assert ex == round(TSYS["exit_before_cut_sec"] + spec["animation"]["out_sec"], 6)
    assert ex <= TSYS["on_word"]["min_hold_sec"]  # the on_word room check leaves space for it
    assert exit_sec_of(spec, None, True) == 0.0  # profiles without the exit rule keep the old hold
    txt, start, lead = "Her açıya döner", 4.39, 0.15
    end, rec = headline_hold(txt, start, 4.434, {"index": 3, "end": 5.85}, None, rt, lead + ex)
    assert rec["held"] and round(end - ex - start, 3) >= round(reading_sec(txt, rt) + lead, 3)
