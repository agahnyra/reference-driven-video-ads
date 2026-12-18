"""G6 headline rules (N-9, selection.json headline_rules): a keyword of at
most 3 words and 18 characters, no ordinal prefix (the number is a chip, plan_meta.text_chips), a counter equals the
numbered steps; the counter is not an unsupported number in the fact check."""
from app.core.rules import load_settings
from app.p4_planning.rules import PlannedSlot, _Ctx, counted, headline_issues
from app.p4_planning.service import text_chips

SEL = load_settings("selection")
HR = SEL.get("headline_rules")


def _ps(i: int, text: str | None, number: int | None = None) -> PlannedSlot:
    return PlannedSlot(index=i, sequence_index=i, role="feature", clip_id=i + 1, shot_id=i + 1, clip_start=0.0,
                       clip_end=3.0, in_point=0.0, out_point=2.0, min_sec=1.0, max_sec=3.0, role_score=0.5,
                       tags={}, valence=None, dominant_emotion=None, on_screen_text=text, number=number)


def _rules(slots):
    c = _Ctx(SEL, [])
    headline_issues(c, slots, HR)
    return [(i.rule, i.level, i.slots) for i in c.issues]


def test_a_keyword_passes_and_a_sentence_does_not():
    assert _rules([_ps(0, "Bandı sök"), _ps(1, "İstediğin açıya"), _ps(2, None)]) == []
    assert _rules([_ps(0, "Vexora telefon tutucu"), _ps(1, "Harita göz hizana yakın")]) == []  # 4 / 24
    out = _rules([_ps(0, "Telefonu panele sağlamca hemen yapıştır"), _ps(1, "Navigasyon artık hep gözünün önünde")])
    assert [r[0] for r in out] == ["headline_length", "headline_length"]
    assert out[0][1] == "advisory_retry"


def test_no_ordinal_prefix():
    for t in ("Birinci: yapıştır", "1. Bandı sök", "2) Çevir", "Üç: hizala", "First: peel"):
        assert ("headline_ordinal", "advisory_retry", [0]) in _rules([_ps(0, t)]), t
    assert _rules([_ps(0, "360° döner")]) == []


def test_a_counter_equals_the_numbered_steps():
    steps = [_ps(0, "3 adımda kur"), _ps(1, "Bandı sök", 1), _ps(2, "Panele bastır", 2), _ps(3, "Telefonu tak", 3)]
    assert _rules(steps) == []
    two = [_ps(0, "3 adımda kur"), _ps(1, "Bandı sök", 1), _ps(2, "Panele bastır", 2)]
    assert ("headline_counter", "advisory_retry", [0]) in _rules(two)
    assert ("headline_counter", "advisory_retry", [0]) in _rules([_ps(0, "Üç şey var"), _ps(1, "Bandı sök")])
    assert counted("Bunda üç şey var", HR) == [3] and counted("360° döner", HR) == []


def test_one_style_per_ad():
    def hl(style):
        return {"treatments": [{"tool": "headline", "params": {"style": style, "entry": "pop"}}]}

    a, b = _ps(0, "Bandı sök"), _ps(1, "Panele bastır")
    a.edit, b.edit = hl("bold_outline"), hl("bold_outline")
    assert _rules([a, b]) == []
    b.edit = hl("boxed")
    assert ("headline_one_style", "advisory_retry", [0, 1]) in _rules([a, b])


def test_number_chips_go_on_the_first_headline_of_each_number():
    chips = text_chips([None, 1, 1, 2, None, 3], ["Hook?", None, "Bandı sök", "Bastır", "x", "Tak"],
                       [10, 11, 12, 13, 14, 15])
    assert chips == {"12": "1", "13": "2", "15": "3"}
    assert text_chips([None, None], ["a", "b"], [1, 2]) == {}


def test_the_counter_is_not_an_unsupported_number():
    from types import SimpleNamespace

    from app.p4_planning.copycheck import plan_text_issues

    bc = SimpleNamespace(ctx={"brief": {}, "facts": []}, extra=[], tag="t")
    steps = [_ps(0, "3 adımda kur"), _ps(1, "Bandı sök", 1), _ps(2, "Panele bastır", 2), _ps(3, "Telefonu tak", 3)]
    assert not [i for i in plan_text_issues(steps, bc) if getattr(i, "token", None) == "3"]
    alone = [_ps(0, "3 adımda kur"), _ps(1, "Bandı sök")]
    assert [i for i in plan_text_issues(alone, bc) if getattr(i, "token", None) == "3"]


def test_the_production_text_system_is_mirrored():
    """edit_tools profiles.production.text_system: one style for every headline (the headline tool's
    style is replaced, so one_style does not fire) and the text gone exit_before_cut_sec plus its fade before the
    cut; other profiles keep the creative's spec."""
    from app.p4_planning.rules import text_windows
    from app.p4_planning.service import with_text_system

    tcfg = load_settings("text_styles")
    base = {**tcfg.get("style_defaults"), "lang": "tr", "keep_case": ["Vexora"]}
    assert with_text_system(base, "punchy") is base and with_text_system(base, None) is base
    spec = with_text_system(base, "production")
    tsys = spec["text_system"]
    assert spec["name"] == tsys["style"] and spec["lang"] == "tr" and spec["keep_case"] == ["Vexora"]
    a, b = _ps(0, "Bandı sök"), _ps(1, "Panele bastır")
    a.edit = {"treatments": [{"tool": "headline", "params": {"style": "bold_outline", "entry": "pop"}}]}
    b.edit = {"treatments": [{"tool": "headline", "params": {"style": "boxed", "entry": "slam"}}]}
    c = _Ctx(SEL, [])
    headline_issues(c, [a, b], HR, spec)
    assert not [i for i in c.issues if i.rule == "headline_one_style"]
    slots = [_ps(0, "Bandı sök"), _ps(1, None), _ps(2, "Tak")]
    for i, s in enumerate(slots):
        s.sequence_index = i
    plain = text_windows(slots, None, tcfg, SEL, base)
    prod = text_windows(slots, None, tcfg, SEL, spec)
    assert prod[0].end == round(max(prod[0].start + 0.4, plain[0].end - tsys["exit_before_cut_sec"] - prod[0].fade),
                                3)
    assert prod[0].end < plain[0].end


def test_a_short_hold_is_taken_when_the_text_is_gone_before_the_cut():
    """A hold that gains less than min_gain_sec is still
    taken when the text is gone exit_before_cut_sec before its new end, no later than the cut it holds over; without
    the production text system the text would cross the cut, so the min_gain refusal stands."""
    from app.p4_planning.rules import entry_lead, exit_sec, reading_sec, slot_text_spec, text_windows
    from app.p4_planning.service import with_text_system

    tcfg = load_settings("text_styles")
    rt = tcfg.get("reading_time")
    base = {**tcfg.get("style_defaults"), "lang": "tr"}
    spec = with_text_system(base, "production")
    gone = spec["text_system"]["exit_before_cut_sec"]

    def run(ts):
        h, a, b = _ps(0, "Bak"), _ps(1, "Kurmak kolay"), _ps(2, None)
        a.sequence_index = b.sequence_index = 1
        sp = slot_text_spec(a.edit, ts, tcfg)
        txt = a.on_screen_text
        full = reading_sec(txt, rt) + entry_lead(sp, txt, False, tcfg) + exit_sec(sp, ts, tcfg)
        gain = min(rt["min_gain_sec"], gone) / 2  # under min_gain_sec, and the text is gone before the cut
        a.out_point = a.in_point + full - gain
        return text_windows([h, a, b], None, tcfg, SEL, ts)[1], gain

    assert gone > 0
    w, gain = run(spec)
    assert w.held and w.why is None
    w, _ = run(base)
    assert not w.held and w.why == "no room in the next slot before its end or the end card"


def test_the_production_end_card_and_text_floor_are_mirrored():
    """The production profile's own end card (style.profile_end_card) sets the card length the planning text and
    narration checks use; text_styles opaque_reading.min_window_sec is the text floor."""
    from app.p4_planning.service import profile_end

    base = {"enabled": True, "sec": 1.8, "min_clip_sec": 0.8, "variant": "standard"}
    assert profile_end(base, "punchy", {}) is base and profile_end(base, None, {}) is base
    rule = load_settings("edit_tools").get("profiles")["production"]["end_card"]
    prod = profile_end(base, "production", {})
    assert (prod["sec"], prod["min_clip_sec"]) == (rule["sec"], rule["min_clip_sec"])
    assert load_settings("text_styles").get("opaque_reading")["min_window_sec"] == 0.4


def test_the_end_card_start_snaps_like_render():
    """The production card start moves to a downbeat (else a beat) with the card between sec_min and
    beat_snap.sec_max; the planning card length is the render's style.snap_card."""
    from app.p4_planning.rules import card_sec
    from app.p4_planning.service import card_grid, profile_end
    from app.p5_render.style import snap_card

    prod = profile_end({"enabled": True, "sec": 1.8, "min_clip_sec": 0.8, "variant": "standard"}, "production", {})
    bs = prod["beat_snap"]
    assert bs["enabled"] and prod["sec_min"] <= prod["sec"] <= bs["sec_max"]
    g = card_grid(None, {"bpm": 109, "beat_sec": 60 / 109, "offset": 0.0, "beats_per_bar": 4})
    assert g["source"] == "cut_grid" and g["downbeats"][1] == g["beats"][4]
    ec = {**{k: prod[k] for k in ("enabled", "sec", "min_clip_sec", "sec_min", "beat_snap")}, "grid": g}
    total, closing = 20.0, 3.3
    want = snap_card(total, min(ec["sec"], closing - ec["min_clip_sec"]), total - closing, ec, g["beats"],
                     g["downbeats"])[0]
    got = card_sec(closing, ec, total)
    assert got == want and prod["sec_min"] - 1e-6 <= got <= bs["sec_max"] + 1e-6
    assert any(abs((total - got) - t) < 1e-3 for t in g["beats"])  # the card starts on a beat of the grid
    assert card_sec(closing, ec) == min(ec["sec"], closing - ec["min_clip_sec"])  # no total: unsnapped
    music = card_grid({"audio": {"beat_grid": {"times": [16.0, 17.5], "downbeats": [17.5]}}})
    assert music["source"] == "audio.beat_grid" and music["downbeats"] == [17.5]
    planned = {"beat_sec": 0.5, "beats_per_bar": 4}  # a cutdown's own grid wins over the parent's music
    assert card_grid({"audio": {"beat_grid": {"times": [1.0]}}}, planned)["source"] == "cut_grid"


def test_a_bare_single_slot_step_keeps_its_chip():
    """Ç-58 (b): a step slot left without its headline (selection.json step_breath_exempt) keeps its number chip so
    the 1-2-3 count stays visible; a number spread over several slots still needs a headline for its chip."""
    from app.p4_planning.service import text_chips

    assert text_chips([None, 1, 2, 3, None], [None, "Diz", None, "Bastır", None], [10, 11, 12, 13, 14]) == \
        {"11": "1", "12": "2", "13": "3"}
    assert text_chips([1, 1, 2, 2], [None, None, "İki", None], [1, 2, 3, 4]) == {"3": "2"}


def test_text_follows_its_spoken_keyword_and_a_late_one_is_an_error():
    """text_on_word (N-9): with the voiceover words, the planning text windows start
    a headline on its spoken keyword (render spoken_word / on_word_start), may carry it across the
    next text-less cut, and flag a keyword spoken too late to read before the slot (or carry) ends."""
    from app.p4_planning.rules import on_word_issues, text_windows
    from app.p4_planning.service import with_text_system

    tcfg = load_settings("text_styles")
    spec = with_text_system({**tcfg.get("style_defaults"), "lang": "tr", "keep_case": []}, "production")
    ow = spec["text_system"]["on_word"]
    assert ow["enabled"] and ow["carry_cut"] and ow["max_lead_sec"] == 0.2 and ow["min_hold_sec"] == 0.3
    slots = [_ps(0, "Bak"), _ps(1, "Bandı sök"), _ps(2, None), _ps(3, "Tak")]
    words = [["Bak", 0.1, 0.4], ["önce", 2.2, 2.4], ["bandını", 2.5, 2.9], ["sök", 2.9, 3.1], ["tak", 6.3, 6.5]]
    w = text_windows(slots, None, tcfg, SEL, spec, words)[1]
    assert w.start == 2.5 and w.on_word["word"] == "bandını" and not w.on_word.get("late")
    words[2] = ["bandını", 3.9, 4.2]  # late in its slot: it reads across the next text-less cut
    w = text_windows(slots, None, tcfg, SEL, spec, words)[1]
    assert w.start == 3.9 and w.held and w.end > 4.0
    assert w.opaque >= w.need - 1e-6  # the hold covers the exit trim and its fade
    slots[2].on_screen_text = "Bastır"  # the next slot has its own text: no carry, the keyword is too late
    wins = text_windows(slots, None, tcfg, SEL, spec, words)
    assert wins[1].start == 2.0 and wins[1].on_word["late"]
    c = _Ctx(SEL, [])
    on_word_issues(c, slots, wins, SEL.get("text_on_word"))
    assert [i.rule for i in c.issues] == ["text_on_word"] and "'bandını'" in c.issues[0].message
    assert text_windows(slots, None, tcfg, SEL, spec)[1].on_word is None  # no voiceover words yet: no timing


def test_text_timing_uses_the_take_only_while_it_says_the_current_script():
    """After a narration edit the stored take is stale (audio rebuilds it before a render): no word timing."""
    from app.p4_planning.service import take_words

    words = [["Sıra", 16.4, 16.6], ["sende,", 16.6, 16.9], ["hadi", 17.0, 17.2]]
    meta = {"audio": {"subtitle_source": "voiceover", "subtitles": {"words": words}},
            "voiceover": {"sentences": [{"text": "Sıra sende, hadi."}]}}
    assert take_words(meta) == words
    meta["voiceover"]["sentences"] = [{"text": "[excited] Sıra sende, [short pause] hadi."}]
    assert take_words(meta) == words  # audio tags are not spoken words
    meta["voiceover"]["sentences"] = [{"text": "Hadi, sıra sende."}]
    assert take_words(meta) is None
    assert take_words({**meta, "audio": {**meta["audio"], "subtitle_source": "speech"}}) is None


def test_the_opening_shows_the_product_in_use_and_the_role_floor_follows_the_gate():
    """hook_in_use (creative review §3 rule 1): at least 1.0 s of the first 2.0 s
    from clips tagged product_in_use (else phone_mounted) = yes, an identifiable product in slot 1; a gated opening
    under the role floor is a warning, not an error."""
    from app.p4_planning.rules import check_plan, hook_eligible, hook_in_use_issues, in_use

    hk = SEL.get("hook_in_use")
    assert in_use({"phone_mounted": "yes"}, hk) and not in_use({"product_in_use": "no", "phone_mounted": "yes"}, hk)
    assert not hook_eligible({"product_in_use": "yes", "product_identifiable": "no"}, hk)
    part = {"product_in_use": "no", "product_identifiable": "no"}
    used = {"product_in_use": "yes", "product_identifiable": "yes"}
    a, b = _ps(0, "Kucakta değil"), _ps(1, None)
    a.tags, b.tags = dict(part), dict(used)
    c = _Ctx(SEL, [])
    hook_in_use_issues(c, [a, b], hk, True)
    assert [i.level for i in c.issues] == ["advisory_retry"] * 2  # 0 s in use in the first 2 s; slot 1 unidentifiable
    c = _Ctx(SEL, [])
    hook_in_use_issues(c, [a, b], hk, False)  # the footage has no in-use clip: it cannot do better
    assert {i.level for i in c.issues} == {"warning"}
    a.tags = dict(used)
    a.role_score, b.role_score = 2.8, 4.0
    issues = [i for i in check_plan([a, b], 4.0, [], SEL, in_use_footage=True)
              if i.rule in ("hook_in_use", "check_role_score")]
    assert [(i.rule, i.level) for i in issues] == [("check_role_score", "warning")]
    a.tags = dict(part)
    issues = [i for i in check_plan([a, b], 4.0, [], SEL, in_use_footage=True) if i.rule == "check_role_score"]
    assert [i.level for i in issues] == ["error"]
