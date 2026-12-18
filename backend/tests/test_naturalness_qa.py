"""Render-QA side of the naturalness standard and the N-12 release gate.

Pure checks over the edit report: N-1 narration continuity, N-7 SFX density and audibility, N-8 treatment
coverage, N-9 text consistency, N-10 state continuity and the offer on the end card."""
import re

from app.core.rules import load_settings
from app.p5_render.qa import n1_narration, n7_sfx, n8_coverage, n9_text, n10_state, release_gate

QA = load_settings("qa")
N = QA.get("naturalness")


def test_n9_ordinal_pattern_catches_an_ordinal_headline():
    assert re.search(N["n9"]["ordinal_pattern"], "Üçüncü: göz hizasında")
    assert not re.search(N["n9"]["ordinal_pattern"], "Bandı sök")


def _vo(n):
    return {"audio": {"items": [{"type": "voiceover", "start": 0.2, "end": 17.0}] * n + [{"type": "music"}]}}


def test_n1_one_take_that_fills_the_ad():
    words = [[f"w{k}", 0.2 + k * 0.5, 0.2 + k * 0.5 + 0.4] for k in range(34)]  # 0.2 .. 17.1 s, 0.1 s pauses
    assert n1_narration(_vo(1), words, 17.6, 20.0, N["n1"])["pass"] is True
    nine = n1_narration(_vo(9), words, 17.6, 20.0, N["n1"])  # 9 separate lines
    assert nine["pass"] is False and "items" in nine["failed_parts"]
    gappy = words[:10] + [[w, s + 1.2, e + 1.2] for w, s, e in words[10:]]
    g = n1_narration(_vo(1), gappy, 17.6, 20.0, N["n1"])
    assert g["pass"] is False and "gaps" in g["failed_parts"]
    short = n1_narration(_vo(1), words[:12], 17.6, 20.0, N["n1"])  # speech over a third of the ad
    assert short["pass"] is False and "cover" in short["failed_parts"]
    assert n1_narration(_vo(1), None, 17.6, 20.0, N["n1"])["pass"] is None
    assert n1_narration({"audio": {"items": [{"type": "music"}]}}, None, 17.6, 20.0, N["n1"])["pass"] is None


def _sfx(ts, rows=None):
    return {"audio": {"mix": {"sfx_layer": {"enabled": True, "placements": [{"t": t} for t in ts],
                                             **({"n7": {"checks": rows}} if rows is not None else {})}}}}


def test_n7_density_gaps_and_audibility():
    good = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 17.6]
    row = [{"measure": "sfx_min_vs_voice_db", "pass": True, "value": 4.0}]
    assert n7_sfx(_sfx(good, row), 17.6, 20.0, N["n7"])["pass"] is True
    sparse = n7_sfx(_sfx([10.999, 11.567, 17.0, 18.4], row), 18.4, 20.0, N["n7"])  # 4 placements, 11 s of silence
    assert sparse["pass"] is False and set(sparse["failed_parts"]) == {"density", "gaps"}
    quiet = n7_sfx(_sfx(good, [{"measure": "sfx_min_vs_voice_db", "pass": False, "value": -15.0}]), 17.6, 20.0,
                   N["n7"])
    assert quiet["pass"] is False and quiet["failed_parts"] == ["audible"]
    assert n7_sfx(_sfx(good), 17.6, 20.0, N["n7"])["pass"] is None  # audibility not measured


def _slots(n, text=()):
    return [{"slot_id": 900 + i, "render": {"text_layer": {"layer": {"start": 0}} if i in text else None}}
            for i in range(n)]


def test_n8_treatment_coverage():
    rep = {"slots": _slots(10, text={0, 2}),
           "editing": {"edit": {"slots": [[], [{"tool": "punch_in"}], [], [], [], [{"tool": "ken_burns"}], [], [],
                                          [], []], "speed_ramps": [{"into": 8, "applied": True}]},
                       "boundaries": [{"kind": "cut"}] * 3 + [{"kind": "whip"}] + [{"kind": "cut"}] * 5}}
    r = n8_coverage(rep, N["n8"])
    assert r["pass"] is True and r["share"] == 0.7 and r["bare"] == [7, 8, 10]
    rep["editing"]["edit"]["speed_ramps"] = []
    rep["editing"]["boundaries"][3] = {"kind": "cut"}
    assert n8_coverage(rep, N["n8"])["pass"] is False  # 4 of 10 slots carry something


def _head(text, font="Montserrat-ExtraBold.ttf", anim="pop", ow=None, start=5.0):
    return {"slot_id": 1, "on_screen_text": text,
            "render": {"text_layer": {"font": font, "animation": anim, "layer": {"start": start},
                                      **({"text_system": {"on_word": ow}} if ow else {})}}}


def test_n9_text_consistency():
    cap = {"audio": {"mix": {"captions": {"burned": "none: keyword text"}}}}
    good = {"slots": [_head("Navigasyon artık göz hizanda", anim="settle"), _head("Bandı sök", ow={
        "matched": True, "start": 4.98, "word": "bandını"}), _head("*Panele* bastır")], **cap}
    assert n9_text(good, 30, N["n9"])["failed_parts"] == ["length"]  # 28 characters, the limit is 24
    good["slots"][0] = _head("Telefon tutucun düşmesin", anim="settle")  # 24 characters: the limit passes
    assert n9_text(good, 30, N["n9"])["pass"] is True
    good["slots"][0] = _head("Göz hizanda", anim="settle")
    assert n9_text(good, 30, N["n9"])["pass"] is True
    mixed = {"slots": [_head("Göz hizanda"), _head("Üçüncü: göz hizasında harita", font="BebasNeue-Regular.ttf",
                                                    anim="word_pop")],
             "audio": {"mix": {"captions": {"words": 7, "hidden_words": {"headline": 14, "end_card": 2}}}}}
    r = n9_text(mixed, 30, N["n9"])
    assert r["pass"] is False
    assert {"one_family", "one_entry", "length", "no_ordinal", "captions_all_or_none"} <= set(r["failed_parts"])
    late = {"slots": [_head("Bandı sök", ow={"matched": True, "start": 4.8, "word": "bandını"})], **cap}
    assert n9_text(late, 30, N["n9"])["failed_parts"] == ["on_word"]  # 0.2 s after its word


def test_n10_state_order_and_offer_on_the_card():
    """The order part reads plan_meta.story_state with the planning stage order, so there is one source."""
    st = load_settings("selection").get("story_continuity")["state"]
    roles = ["hook", "usage", "usage", "usage", "closing"]
    slots = [{"slot_id": 10 + k, "role": r} for k, r in enumerate(roles)]
    card = {"slots": slots, "editing": {"end_card": {"sec": 2.4, "copy": {"offers": ["Ücretsiz kargo",
                                                                                  "Kapıda ödeme"]}}}}
    offers = ["Ücretsiz kargo", "Kapıda ödeme"]
    # slot 4 shows the sticker (prepared) after mounting (installed); the hook's in_use is exempt
    story = {"10": "in_use", "11": "prepared", "12": "installed", "13": "prepared", "14": None}
    r = n10_state(card, story, "demo_howto", offers, N["n10"], st)
    assert r["pass"] is False and r["parts"]["order"]["backwards"] == [{"slot": 4, "stage": "prepared",
                                                                        "after": "installed", "after_rule": None}]
    fine = {**story, "13": "in_use"}
    assert n10_state(card, fine, "demo_howto", offers, N["n10"], st)["pass"] is True
    assert n10_state(card, story, "listicle", offers, N["n10"], st)["parts"]["order"]["pass"] is None
    assert n10_state(card, None, "demo_howto", offers, N["n10"], st)["parts"]["order"].get("missing")
    # a step back after a holder that only rests on the dashboard (holder_attached=yes) is a warning
    src = {"11": {"source": "tags", "rule": "tape_on=no"}, "12": {"source": "tags", "rule": "holder_attached=yes"},
           "13": {"source": "tags", "rule": "tape_on=no"}}
    w = n10_state(card, story, "demo_howto", offers, N["n10"], st, src)
    assert w["pass"] is True and "advisory" in w["parts"]["order"]["warning"]
    hard = {**src, "12": {"source": "tags", "rule": "phone_mounted=yes"}}
    assert n10_state(card, {**story, "12": "in_use"}, "demo_howto", offers, N["n10"], st, hard)["pass"] is False
    no_offer = {"slots": slots, "editing": {"end_card": {"sec": 1.601, "copy": {"offers": []}}}}
    assert n10_state(no_offer, fine, "demo_howto", offers, N["n10"], st)["failed_parts"] == ["offer"]
    assert n10_state(no_offer, {"10": None}, "demo_howto", [], N["n10"], st)["pass"] is None


def test_n12_release_gate_needs_a_named_waiver():
    checks = {"PQ-3": {"pass": True}, "PQ-10": {"pass": False}, "N-11": {"pass": None, "missing": True},
              "PQ-12": {"pass": None}}
    g = release_gate(checks, 258, [], N["release"])
    assert not g["deliverable"] and g["blocking"] == ["PQ-10", "N-11"]
    w = [{"creative_id": 258, "check": "PQ-10", "by": "operator", "reason": "card length accepted for review"},
         {"creative_id": 258, "check": "N-11", "by": "", "reason": "no name"},
         {"creative_id": 259, "check": "N-11", "by": "operator", "reason": "other creative"}]
    g2 = release_gate(checks, 258, w, N["release"])
    assert g2["blocking"] == ["N-11"] and g2["waived"][0]["by"] == "operator"
    w.append({"creative_id": 258, "check": "N-11", "by": "user", "reason": "listened, accepted"})
    assert release_gate(checks, 258, w, N["release"])["deliverable"]


# ----------------------------------------------------------------------------- N-3 rhythm, audio gates, N-6 music
def _cuts(starts, role_at=None):
    ends = starts[1:] + [starts[-1] + 2.0]
    return [{"output_in": a, "output_out": b, "role": (role_at or {}).get(k, "usage")}
            for k, (a, b) in enumerate(zip(starts, ends, strict=False))]


def test_n3_metronome():
    from app.p5_render.qa import n3_metronome

    cuts = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    rep = {**_vo(1), "slots": _cuts(cuts)}
    metronome = [["w", c + 0.15, c + 0.5] for c in cuts]  # cut -> 0.15 s -> sentence, every time
    m = n3_metronome(rep, metronome, 12.0, N["n3"])
    assert m["pass"] is False and set(m["failed_parts"]) == {"spread", "repeats"}
    varied = [["w", c + d, c + d + 0.4] for c, d in zip(cuts, [0.1, -0.2, 0.45, 0.05, 0.3, -0.1], strict=False)]
    assert n3_metronome(rep, varied, 12.0, N["n3"])["pass"] is True
    three = [["w", c + d, c + d + 0.4] for c, d in zip(cuts, [0.1, -0.2, 0.3, 0.3, 0.3, 0.05], strict=False)]
    r = n3_metronome(rep, three, 12.0, N["n3"])
    assert r["pass"] is False and r["failed_parts"] == ["repeats"]
    assert n3_metronome(rep, None, 12.0, N["n3"])["pass"] is None  # a voiceover without words: missing
    assert n3_metronome({"audio": {"items": []}, "slots": _cuts(cuts)}, None, 12.0, N["n3"])["pass"] is None


def test_audio_gates_read_the_voiceover_status():
    from app.p5_render.qa import audio_gate

    rows = [{"gate": "N-2", "measure": "syllables_per_sec", "value": 6.1, "min": 5.5, "max": 7.0, "pass": True},
            {"gate": "N-5", "measure": "f0_std_st", "value": 2.1, "min": 4.4, "pass": False}]
    pm = {"audio": {"voiceover": {"generated": True, "naturalness": {"checks": rows}}}}
    assert audio_gate(pm, "N-2")["pass"] is True
    assert audio_gate(pm, "N-5")["pass"] is False
    n4 = audio_gate(pm, "N-4")
    assert n4["pass"] is None and n4.get("missing")
    assert audio_gate({"audio": {"voiceover": {"generated": False}}}, "N-2")["pass"] is None


def test_n2_gate_follows_the_stored_language_window():
    # N-2 is judged per language when the take is measured; render QA reads the stored rows, so an English read
    # passes on the English window and a Turkish read gives the same verdict and detail as the flat limits (golden)
    from app.p4_planning.audio import naturalness as nat
    from app.p5_render.qa import audio_gate

    lims = load_settings("audio").get("naturalness")["limits"]
    flat = {k: {x: y for x, y in v.items() if x != "by_lang"} for k, v in lims.items()}
    tr_win, en_win = nat.limits_for(lims, "tr")["syllables_per_sec"], nat.limits_for(lims, "en")["syllables_per_sec"]
    assert en_win["lang"] == "en" and "lang" not in tr_win and (en_win["min"], en_win["max"]) != (5.5, 7.0)

    def qa(rate, limits):
        rows = nat.gate({"syllables_per_sec": rate}, limits)
        return audio_gate({"audio": {"voiceover": {"generated": True, "naturalness": {"checks": rows}}}}, "N-2")

    for rate in (4.0, en_win["min"] - 0.01, en_win["min"], 5.2, 5.49, 5.5, 6.1, en_win["max"], en_win["max"] + 0.01,
                 7.0, 7.01, 7.5):
        tr = qa(rate, nat.limits_for(lims, "tr"))
        assert tr == qa(rate, flat)  # the Turkish read: same verdict and detail as the flat limits
        assert tr["pass"] is (5.5 <= rate <= 7.0)
        en = qa(rate, nat.limits_for(lims, "en"))
        assert en["pass"] is (en_win["min"] <= rate <= en_win["max"])
        part = en["parts"]["syllables_per_sec"]
        assert (part["min"], part["max"], part["value"]) == (en_win["min"], en_win["max"], rate)
    # a natural English pace under the Turkish floor passes on the English window only
    assert qa(5.0, nat.limits_for(lims, "en"))["pass"] is True and qa(5.0, flat)["pass"] is False


def test_n6_steady_bed_one_dropout_hit_ending():
    from app.p5_render.qa import n6_music

    steady = {"checks": [{"gate": "N-6", "measure": "music_speech_spread_db", "value": 1.8, "max": 3.0,
                          "pass": True}]}
    good = {"audio": {"items": [{"type": "music"}], "mix": {"music": [
        {"bed": {"steady": steady}, "dropout": {"start": 9.7, "end": 10.0}, "edit": {"release_at": 20.0}}]}},
        "slots": _cuts([0.0, 5.0, 10.0], {2: "climax"})}
    assert n6_music(good, N["n6"])["pass"] is True
    fade = {**good, "audio": {**good["audio"], "mix": {"music": [
        {"bed": {"steady": steady}, "dropout": None, "edit": {"release_at": None}}]}}}
    f = n6_music(fade, N["n6"])
    assert f["pass"] is False and set(f["failed_parts"]) == {"dropout", "ending"}
    old = {**good, "audio": {**good["audio"], "mix": {"music": [{"bed": {}, "edit": {}}]}}}
    assert n6_music(old, N["n6"]).get("missing")
    assert n6_music({"audio": {"items": [{"type": "voiceover"}]}, "slots": []}, N["n6"])["pass"] is None


def test_duck_depths_per_interval():
    import numpy as np

    from app.p5_render.qa import duck_db

    t = np.array([1.0, 5.0])
    g = duck_db(t, [[0.5, 1.5], [4.5, 5.5]], [-12.0, -6.0], 0.0, 0.0)
    assert g.tolist() == [-12.0, -6.0]
    assert duck_db(t, [[0.5, 1.5]], -10.0, 0.0, 0.0).tolist() == [-10.0, 0.0]


def test_release_gate_counts_unmeasured_audio_gates():
    """An unmeasured N-11 (listening, critical) blocks; an unmeasured N-2 is a listed recommendation."""
    from app.p5_render.qa import advisory_checks

    miss = {"pass": None, "missing": True}
    gate = release_gate({"N-2": miss, "N-11": miss, "N-3": {"pass": True}}, 1, [], N["release"], advisory_checks())
    assert gate["deliverable"] is False and gate["blocking"] == ["N-11"] and gate["advisory"] == ["N-2"]


def test_a_required_voiceover_that_is_missing_fails_n1():
    """A brief that requires a voiceover fails N-1 when the ad has no narration."""
    from types import SimpleNamespace

    from app.p5_render.qa import vo_required

    music_only = {"audio": {"items": [{"type": "music", "start": 0.0}]}}
    assert n1_narration(music_only, None, 17.6, 20.0, N["n1"])["pass"] is None  # no brief rule: N/A
    why = vo_required(SimpleNamespace(brief_id=10, audio_mode="ai", voiceover={"lang": "tr"}), N["vo_required"])
    assert why and "brief 10" in why
    res = n1_narration(music_only, None, 17.6, 20.0, N["n1"], why)
    assert res["pass"] is False and res["required_by"] == why
    assert vo_required(SimpleNamespace(brief_id=3, audio_mode="original", voiceover=None), N["vo_required"]) is None
    assert vo_required(SimpleNamespace(brief_id=4, audio_mode="ai", voiceover=None), N["vo_required"]) is None


def test_render_refuses_a_required_voiceover_that_is_not_generated():
    """render_plan stops before anything is rendered when a required voiceover is not generated."""
    from types import SimpleNamespace

    import pytest

    from app.p5_render.service import RenderError, voiceover_ready

    brief = SimpleNamespace(brief_id=10, audio_mode="ai", voiceover={"lang": "tr"})

    def plan(status):
        return SimpleNamespace(plan_meta={"audio": {"voiceover": {"status": status}}} if status else {})

    voiceover_ready(brief, plan("generated"))  # ready: no error
    for st in (None, "script only: TTS not configured", "no lines"):
        with pytest.raises(RenderError, match="requires a voiceover.*nothing rendered"):
            voiceover_ready(brief, plan(st))
    voiceover_ready(SimpleNamespace(brief_id=3, audio_mode="original", voiceover=None), plan(None))  # not required


def test_n9_accepts_a_text_just_before_its_word_and_captions_as_a_sidecar():
    """A headline up to max_lead_sec before its spoken keyword passes. A caption sidecar by design is not judged as
    burned captions, but it must exist."""
    from app.p5_render.qa import check_captions

    def rep(start, word_at):
        tl = {"font": "Montserrat-Black", "animation": "pop", "layer": {"start": start, "end": start + 1.5},
              "text_system": {"on_word": {"matched": True, "word": "kollar", "start": word_at}}}
        return {"slots": [{"slot_id": 1, "on_screen_text": "Kollar kavrar", "render": {"text_layer": tl}}]}

    assert n9_text(rep(8.25, 8.39), 30, N["n9"])["parts"]["on_word"]["pass"] is True  # 0.14 s early
    assert n9_text(rep(7.735, 8.39), 30, N["n9"])["parts"]["on_word"]["pass"] is False  # on the cut: too early
    assert n9_text(rep(8.5, 8.39), 30, N["n9"])["parts"]["on_word"]["pass"] is False  # late (over 2 frames)
    cap = {"burned": "none: keyword text and chips only", "mode": "sidecar"}
    side = {"file": "creatives/144/262/captions.srt", "format": "srt", "cues": 9}
    cfg = load_settings("qa").get("captions")
    with_side = {"audio": {"mix": {"captions": cap}, "captions_sidecar": side}}
    r = check_captions(with_side, 1080, cfg)
    assert r["pass"] is None and "sidecar by design" in r["why"]
    r = check_captions({"audio": {"mix": {"captions": cap}, "captions_sidecar": None}}, 1080, cfg)
    assert r["pass"] is False and "no sidecar" in r["why"]


def test_n7_counts_a_riser_from_its_start():
    """An end-card riser lands at 17.6 but is heard from 15.77. Counted at its "t", the stretch 13.75 -> 17.6 reads
    as a 3.85 s gap; counted from its start, it is 2.02 s."""
    row = [{"measure": "sfx_min_vs_voice_db", "pass": True, "value": 4.0}]
    pl = [{"t": t, "start": t - 0.05, "sound": "whoosh"} for t in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 13.75)]
    pl.append({"t": 17.6, "start": 15.77, "sound": "riser"})
    rep = {"audio": {"mix": {"sfx_layer": {"enabled": True, "placements": pl, "n7": {"checks": row}}}}}
    g = n7_sfx(rep, 18.0, 20.0, N["n7"])["parts"]["gaps"]
    assert g["pass"] is True and g["longest_sec"] == 2.23  # 15.77 -> 18.0 end card
    pl[-1]["sound"] = "hit"  # any other sound still counts at its moment
    assert n7_sfx(rep, 18.0, 20.0, N["n7"])["parts"]["gaps"]["pass"] is False


# ----------------------------------------------------------------------------- N-13 cold-viewer comprehension
def _heads(items):
    return {"slots": [{"slot_id": k, "on_screen_text": t, "render": {"text_layer": {"layer": {"start": a, "end": b}}}}
                      for k, (t, a, b) in enumerate(items)]}


def test_n13_code_parts_catch_an_ad_that_never_names_its_category_or_brand():
    """Headlines '3 şey var' 0-1.4, 'Her açıya döner' 4.39-5.8, 'Kollar kavrar' 8.39-9.5,
    'Park numaran' 13.94-15.9; brand never spoken, card at 17.6."""
    from app.p5_render.qa import category_noun, n13_code

    cfg = N["n13"]
    cat = category_noun({}, "Vexora 360° Araç İçi Telefon Tutucu", cfg)
    assert cat["phrase"] == "Telefon Tutucu" and cat["source"].startswith("BRIEF.product_name")
    assert category_noun({"category_noun": "telefon tutucu"}, "x", cfg)["source"] == "brand_kit.category_noun"
    rep = _heads([("3 şey var", 0.0, 1.4), ("Her açıya döner", 4.39, 5.8), ("Kollar kavrar", 8.39, 9.5),
                  ("Park numaran", 13.94, 15.9)])
    words = [["Bir", 2.1, 2.3], ["üç", 2.3, 2.5], ["dönüyor", 4.39, 4.8]]
    p = n13_code(rep, words, 17.6, 20.0, cfg, cat, "Vexora", ["Türkiye'nin her yerine ücretsiz kargo."])
    assert p["category_by"]["pass"] is False and p["brand_by"]["pass"] is False
    assert p["text_gaps"]["pass"] is False and [1.4, 4.39] in p["text_gaps"]["untexted"]
    assert p["no_content_free"]["content_free"][0]["why"] == "a bare count"
    # a passing ad: category in the hook headline, brand spoken at 3.1 s, text all along, no empty headline
    good = _heads([("Telefon tutucun düşmesin", 0.0, 2.2), ("Vexora ile göz hizanda", 2.6, 4.6),
                   ("Her açıya döner", 5.0, 7.0), ("Kollar sıkı kavrar", 7.4, 9.6),
                   ("Park numaran üstünde", 10.0, 12.2),
                   ("Navigasyon göz hizanda", 12.6, 14.8), ("Sıra sende Vexora", 15.2, 17.2)])
    q = n13_code(good, [["Vexora", 3.1, 3.5]], 17.6, 20.0, cfg, cat, "Vexora", ["Vexora"])
    assert all(v["pass"] is True for v in q.values()), q


def test_n13_count_idioms_and_fact_counts_are_content_bare_counts_are_not():
    """A count headline carries content when its words begin with a listed idiom ("One step ahead") or a word after
    the count names a verified fact. "3 reasons to replay" and "3 reasons you'll love it" stay bare: there is no
    broad content-word rule."""
    from app.p5_render.qa import n13_code, n13_content_free, n13_count_exemption, n13_fact_keys

    cfg = N["n13"]
    game_keys = n13_fact_keys(["Reach the exit before your energy runs out.",
                               "Short journeys. Deep runs. One more hex.", "Hexlon"], cfg)
    product_keys = n13_fact_keys(["Telefon hem yatay hem dikey kullanılabilir.", "Vexora"], cfg)
    assert n13_content_free("One step ahead", game_keys, cfg) is None
    assert n13_count_exemption("One step ahead", game_keys, cfg) == {"by": "idiom", "idiom": "one step ahead"}
    assert n13_content_free("Bir adım önde", product_keys, cfg) is None
    assert n13_count_exemption("BİR ADIM ÖNDE", product_keys, cfg) == {"by": "idiom", "idiom": "bir adım önde"}
    assert n13_count_exemption("3 reasons: deep runs", game_keys, cfg) == {"by": "fact keyword", "word": "deep"}
    for bare in ("3 reasons to replay", "3 reasons you'll love it", "3 things", "3 steps", "3 neden var", "Bir adım"):
        assert n13_content_free(bare, game_keys | product_keys, cfg) == "a bare count", bare
    assert n13_content_free("One step aheadish", game_keys, cfg) == "a bare count"  # whole words, never a word prefix
    assert n13_content_free("Stay one step ahead", game_keys, cfg) is None  # not a count at all
    assert n13_content_free("Look", game_keys, cfg) == "a prompt with no fact keyword"
    assert n13_content_free("Look: deep runs", game_keys, cfg) is None
    rep = _heads([("Can you outrun wolves?", 0.0, 1.7), ("One step ahead", 1.9, 3.0),
                  ("3 reasons to replay", 3.2, 4.4)])
    p = n13_code(rep, [["Hexlon", 0.5, 0.9]], 6.0, 8.0, cfg, {"phrase": None}, "Hexlon",
                 ["Short journeys. Deep runs. One more hex."])["no_content_free"]
    assert p["pass"] is False and [e["text"] for e in p["content_free"]] == ["3 reasons to replay"]
    assert p["count_with_content"] == [{"text": "One step ahead", "at": 1.9, "by": "idiom", "idiom": "one step ahead"}]


def test_pq18_frame_integrity_clip_part_decides_observed_is_advisory():
    """PQ-18 fails when a footage clip carries recording_artifact "yes" (for example a screen recording that
    captures itself) or a failed screen check; unchecked clips are listed, never failed. The model's whole-ad answer
    is only recorded and never decides, because a review can read such an ad as "no"."""
    from app.p5_render.qa import pq18_clips, pq18_integrity, release_gate

    ocfg = QA.get("pq_observed")
    rep = {"slots": [{"slot_id": k, "clip_id": c, "output_in": 2.0 * k} for k, c in enumerate((535, 544, 470, 600))]}
    no = {"recording_artifact": {"value": "no", "at_sec": [], "reason": "clean"}}
    yes = {"recording_artifact": {"value": "yes", "at_sec": [1.2], "reason": "a smaller copy inside the picture"}}
    screen = {535: no, 544: yes, 470: {"value": "phone"}, 600: no}  # 470 has no recording_artifact answer: unchecked
    part = pq18_clips(rep, screen, 6.0)  # the slot of 600 starts at the end card: not footage
    assert part["pass"] is False and part["artifact"] == [{"clip_id": 544, "at_sec": [1.2],
                                                            "reason": "a smaller copy inside the picture"}]
    assert part["unchecked"] == [470] and part["clean"] == 1
    trace = {"model_version": "m", "instruction": "final_video_review.md@1.7",
             "rationales": {"integrity": {"text": "none seen", "at_sec": 0.0}}}
    failed = pq18_integrity({"recording_artifact": "no"}, trace, ocfg, part)  # the observed "no" cannot clear it
    assert failed["pass"] is False and failed["observed_advisory"]["answers"] == {"recording_artifact": "no"}
    assert release_gate({"PQ-18": failed}, 293, [], N["release"])["blocking"] == ["PQ-18"]
    screen[544] = no
    clean = pq18_clips(rep, screen, 6.0)
    assert clean["pass"] is True
    seen = pq18_integrity({"recording_artifact": "yes"}, trace, ocfg, clean)  # an observed "yes" is only recorded
    assert seen["pass"] is True and seen["observed_advisory"]["rationale"]["text"] == "none seen"
    old = pq18_integrity({"recording_artifact": "no"}, {**trace, "instruction": "final_video_review.md@1.6"}, ocfg,
                         clean)
    assert old["pass"] is True and old["observed_advisory"] is None
    screen[544] = {"value": None, "error": "timeout"}  # a failed screen check is excluded upstream: fails here
    assert pq18_clips(rep, screen, 6.0)["check_failed"][0]["clip_id"] == 544
    unanswered = pq18_integrity(None, {}, ocfg, pq18_clips(rep, {}, 6.0))  # nobody answered: N/A, never blocks
    assert unanswered["pass"] is None and not unanswered.get("missing")
    assert release_gate({"PQ-18": unanswered}, 1, [], N["release"])["deliverable"] is True


def test_n13_observed_partly_fails_and_old_reviews_block():
    from app.p5_render.qa import n13_comprehension

    ocfg = QA.get("pq_observed")
    trace = {"instruction": "final_video_review.md@1.6", "model_version": "m",
             "rationales": {"comprehension": {"text": "a phone holder for the car", "at_sec": 4.0}}}
    yes = {"cold_in_use_2s": "yes", "cold_kind_3s": "yes", "cold_what_it_does": "yes", "cold_hero_last": "yes",
           "cold_front_last": "facing"}
    code = {"category_by": {"pass": True}}
    r = n13_comprehension(yes, trace, None, ocfg, code)
    assert r["pass"] is True and r["one_phrase"] == "a phone holder for the car"
    assert n13_comprehension({**yes, "cold_kind_3s": "partly"}, trace, None, ocfg, code)["pass"] is False
    # an edge-on or back view of the last frame fails; "what it does" is a record, never a blocker
    assert n13_comprehension({**yes, "cold_front_last": "edge_on"}, trace, None, ocfg, code)["pass"] is False
    rec = n13_comprehension({**yes, "cold_what_it_does": "no"}, trace, None, ocfg, code)
    assert rec["pass"] is True and rec["recorded"] == {"cold_what_it_does": "no"}
    old = n13_comprehension(yes, {**trace, "instruction": "final_video_review.md@1.5"}, None, ocfg, code)
    assert old["pass"] is None and old["missing"] is True
    # N-13 is a recommendation: an unmeasured N-13 does not block
    from app.p5_render.qa import advisory_checks

    assert "N-13" not in N["release"]["missing_blocks"] and "N-13" in advisory_checks()


def test_n13_hero_clip_reads_the_last_footage_clip_tags():
    """The last footage slot before the end card must show the product in use with no hand over it."""
    from app.p5_render.qa import n13_hero_clip

    cfg = N["n13"]
    rep = {"slots": [{"slot_id": 1, "clip_id": 431, "output_in": 12.0},
                     {"slot_id": 2, "clip_id": 433, "output_in": 16.5},
                     {"slot_id": 3, "clip_id": None, "output_in": 17.6}]}
    good = {"product_in_use": "yes", "hand_occludes_product": "no"}
    r = n13_hero_clip(rep, {433: {"tags": good}}, 17.6, cfg)
    assert r["pass"] is True and r["clip_id"] == 433
    assert n13_hero_clip(rep, {433: {"tags": {**good, "hand_occludes_product": "yes"}}}, 17.6, cfg)["pass"] is False
    assert n13_hero_clip(rep, {433: {"tags": {**good, "product_in_use": "no_to_yes"}}}, 17.6, cfg)["pass"] is False
    gone = n13_hero_clip(rep, {433: {"tags": {"product_in_use": "yes"}}}, 17.6, cfg)
    assert gone["pass"] is None and gone["missing"] is True
    assert n13_hero_clip(rep, {431: {"tags": good}}, 16.5, cfg)["clip_id"] == 431  # a card at 16.5: 431 is the last


def test_n13_hero_clip_is_not_applicable_to_a_game():
    """A game has no physical product in use, so hero_clip is N/A for the game_app vertical. It is not missing, so
    it does not hold the release; a product is still judged."""
    from app.p5_render.endcard_style import vertical_of
    from app.p5_render.qa import n13_hero_clip

    cfg, sel = N["n13"], load_settings("end_cards").get("selection")
    assert cfg["hero_na_verticals"] == ["game_app"]
    assert (vertical_of("install", sel), vertical_of("purchase", sel)) == ("game_app", "product")
    rep = {"slots": [{"slot_id": 1095, "clip_id": 530, "output_in": 14.4}, {"slot_id": 2, "clip_id": None,
                                                                            "output_in": 17.6}]}
    game = n13_hero_clip(rep, {530: {"tags": {}}}, 17.6, cfg, vertical_of("install", sel))
    assert game["pass"] is None and not game.get("missing") and game["vertical"] == "game_app"
    prod = n13_hero_clip(rep, {530: {"tags": {}}}, 17.6, cfg, vertical_of("purchase", sel))
    assert prod["pass"] is None and prod["missing"] is True  # untagged product clip still holds the gate
    assert n13_hero_clip(rep, {530: {"tags": {"product_in_use": "no", "hand_occludes_product": "no"}}}, 17.6, cfg,
                         "product")["pass"] is False


def test_n13_hero_clip_judges_the_hand_on_the_slot_window():
    """Real hand moments: the clip tag stays "no" (share 0.375) but the palm covers the holder at clip time 1.5-3.5 s.
    A last slot over that stretch fails; one from 4.0 s passes."""
    from app.p5_render.qa import n13_hero_clip

    cfg = N["n13"]
    moments = [{"t": t + 0.5, "value": v} for t, v in enumerate("n y y y n n n n".split())]
    moments = [{**m, "value": {"y": "yes", "n": "no"}[m["value"]]} for m in moments]
    clip = {428: {"tags": {"product_in_use": "yes", "hand_occludes_product": "no"}, "start": 386.433,
                  "hand_moments": moments}}

    def last(a, b):
        return {"slots": [{"slot_id": 9, "clip_id": 428, "output_in": 15.0, "render_in": a, "render_out": b}]}

    over = n13_hero_clip(last(386.433 + 1.2, 386.433 + 2.4), clip, 17.6, cfg)
    assert over["pass"] is False and over["tags"]["hand_occludes_product"] == "yes"
    clear = n13_hero_clip(last(386.433 + 4.0, 386.433 + 5.2), clip, 17.6, cfg)
    assert clear["pass"] is True and [m["t"] for m in clear["hand_moments"]] == [4.5]
    edge = n13_hero_clip(last(386.433 + 3.7, 386.433 + 5.0), clip, 17.6, cfg)  # 3.5 lies within the 0.25 s pad
    assert edge["pass"] is False
    # a slot running under the end card (16.5-20.0, card at 17.6) is judged only up to the card
    under = {"slots": [{"slot_id": 9, "clip_id": 428, "output_in": 15.0, "output_out": 20.0,
                        "render_in": 386.433 + 4.0, "render_out": 386.433 + 9.0}]}
    assert n13_hero_clip(under, clip, 16.0, cfg)["window_clip_sec"] == [4.0, 5.0]
    # a clip whose hand tag is "yes" overall still passes on a clear window: the window decides when moments exist
    clip[428]["tags"]["hand_occludes_product"] = "yes"
    assert n13_hero_clip(last(386.433 + 4.0, 386.433 + 5.2), clip, 17.6, cfg)["pass"] is True


def test_n13_hero_clip_facing_moments_fail_only_on_no():
    """Facing moments share the hand moments' t. On the last slot's window a "no" fails and "partly" passes, since
    a clip can read "partly" at every sampled moment while its final frame is square-on."""
    from app.p5_render.qa import n13_hero_clip

    cfg = N["n13"]
    ts = [0.48, 1.45, 2.41, 3.38, 4.35, 5.31, 6.28, 7.25]
    clip = {433: {"tags": {"product_in_use": "yes", "hand_occludes_product": "no"}, "start": 456.267,
                  "hand_moments": [{"t": t, "value": "no"} for t in ts],
                  "facing_moments": [{"t": t, "value": "partly"} for t in ts]}}
    rep = {"slots": [{"slot_id": 1021, "clip_id": 433, "output_in": 16.5, "output_out": 20.0,
                      "render_in": 459.5, "render_out": 463.0}]}
    r = n13_hero_clip(rep, clip, 17.6, cfg)  # window: clip time 3.23-4.33 s
    assert r["pass"] is True and r["tags"]["product_facing_viewer"] == ["partly", "partly"]
    clip[433]["facing_moments"][4]["value"] = "no"  # 4.35 s, inside the window
    assert n13_hero_clip(rep, clip, 17.6, cfg)["pass"] is False
    clip[433]["facing_moments"][4]["value"] = "yes"
    clip[433]["facing_moments"][0]["value"] = "no"  # 0.48 s, outside the window: not seen
    assert n13_hero_clip(rep, clip, 17.6, cfg)["pass"] is True
    del clip[433]["facing_moments"]  # no facing moments: not judged in code
    r = n13_hero_clip(rep, clip, 17.6, cfg)
    assert r["pass"] is True and "product_facing_viewer" not in r["tags"]


def test_n13_say_show_on_take_words_and_rendered_slots():
    """A take sentence naming a fact plays >= 70 % over clips that show it; an editor's logged override counts its
    clip and is named; a clip without features_visible does not count; the end card shows nothing."""
    from app.p4_planning.narration import say_show_facts
    from app.p5_render.qa import n13_say_show, take_sentences

    cfg = N["n13"]
    facts = say_show_facts(load_settings("selection").get("say_show"), [
        "360° dönen tabanı sayesinde telefon istenen açıya çevrilebilir.",
        "Yapışkan tabanıyla gösterge paneline kurulur."])
    rot, ins = facts[0][1], facts[1][1]
    words = [["Tam", 0.2, 0.4], ["tur", 0.4, 0.6], ["döner.", 0.6, 2.2],
             ["Bandını", 3.0, 3.4], ["sök,", 3.4, 3.8], ["panele", 3.9, 4.3], ["bastır.", 4.3, 5.0]]
    assert [t for t, _, _ in take_sentences(words)] == ["Tam tur döner.", "Bandını sök, panele bastır."]
    rep = {"slots": [{"slot_id": 1, "clip_id": 431, "output_in": 0.0, "output_out": 2.0},
                     {"slot_id": 2, "clip_id": 425, "output_in": 2.0, "output_out": 3.5},
                     {"slot_id": 3, "clip_id": 426, "output_in": 3.5, "output_out": 6.0}]}
    shows = {431: [rot], 425: [], 426: [ins]}
    r = n13_say_show(rep, words, 6.0, facts, shows, None, cfg)
    assert r["pass"] is True and {x["id"] for x in r["rows"]} == {"rotate", "install"}
    rot_row = next(x for x in r["rows"] if x["id"] == "rotate")
    assert rot_row["share"] == 0.9 and rot_row["showing_slots"] == [1]  # 1.8 of 2.0 s over clip 431
    # the install sentence over a clip with no features_visible and the end card from 4.0 s: 0.5 / 2.0
    late = {"slots": rep["slots"][:2] + [{"slot_id": 3, "clip_id": 426, "output_in": 3.5, "output_out": 4.0}]}
    words2 = words[:3] + [["Bandını", 2.4, 2.8], ["sök,", 2.8, 3.2], ["panele", 3.3, 3.8], ["bastır.", 3.8, 4.4]]
    f = n13_say_show(late, words2, 4.0, facts, shows, None, cfg)
    assert f["pass"] is False and f["failed"][0]["id"] == "install" and f["failed"][0]["share"] == 0.25
    ovr = [{"clip_id": 425, "fact_id": "install", "reason": "film peel, an install step", "user_id": 1,
            "at": "2026-12-11", "source": "editor override"}]
    g = n13_say_show(late, words2, 4.0, facts, shows, ovr, cfg)
    row = next(x for x in g["rows"] if x["id"] == "install")
    assert g["pass"] is True and row["share"] == 0.8 and row["overrides"]["2"]["reason"] == "film peel, an install step"
    # an unobserved clip (no features_visible key) never counts and is listed
    h = n13_say_show(late, words2, 4.0, facts, {431: [rot], 425: None, 426: [ins]}, None, cfg)
    assert next(x for x in h["rows"] if x["id"] == "install")["unobserved_slots"] == [2]
    assert n13_say_show(rep, None, 6.0, facts, shows, None, cfg)["pass"] is None


def test_n13_say_show_measures_the_fact_clause():
    """A fact is measured on the clause that names it. "Hep göz hizanda; kargo ücretsiz, kapıda ödeme, hemen sipariş
    ver." runs 15.54-19.42 over an eye-level clip until the card at 17.54: the whole sentence scores 0.51, the
    clause 1.0."""
    from app.p4_planning.narration import say_show_facts
    from app.p5_render.qa import n13_say_show

    cfg = N["n13"]
    eye = "Navigasyonu göz hizasına yakın bir açıda görmeyi kolaylaştırır."
    ins = "Yapışkan tabanıyla gösterge paneline kurulur."
    facts = say_show_facts(load_settings("selection").get("say_show"), [eye, ins])
    words = [["Hep", 15.54, 15.7], ["göz", 15.72, 15.95], ["hizanda;", 15.97, 16.52], ["kargo", 16.7, 17.0],
             ["ücretsiz,", 17.02, 17.5], ["kapıda", 17.6, 17.9], ["ödeme,", 17.92, 18.3], ["hemen", 18.4, 18.7],
             ["sipariş", 18.72, 19.1], ["ver.", 19.12, 19.42]]
    rep = {"slots": [{"slot_id": 8, "clip_id": 433, "output_in": 14.0, "output_out": 20.0}]}
    shows = {433: [eye]}
    whole = n13_say_show(rep, words, 17.54, facts, shows, None, cfg)  # no clause marks: the whole sentence
    assert whole["pass"] is False and whole["rows"][0]["share"] == 0.515
    r = n13_say_show(rep, words, 17.54, facts, shows, None, cfg, [";", ":"])
    row = r["rows"][0]
    assert r["pass"] is True and row["clause"] == "Hep göz hizanda;" and row["spoken"] == [15.54, 16.52]
    assert row["share"] == 1.0 and row["text"].startswith("Hep göz hizanda; kargo")
    # both clauses around the ":" name install (kurma, band/bastır): the span runs from the first to the last
    w2 = [["Kurması", 1.0, 1.4], ["kolay:", 1.4, 1.9], ["bandı", 2.0, 2.3], ["sök,", 2.3, 2.6], ["bastır.", 2.7, 3.2]]
    r2 = n13_say_show({"slots": [{"slot_id": 1, "clip_id": 426, "output_in": 0.0, "output_out": 5.0}]}, w2, None,
                      facts, {426: [ins]}, None, cfg, [";", ":"])
    assert r2["rows"][0]["spoken"] == [1.0, 3.2] and "clause" not in r2["rows"][0]
    # only the second clause names it: the span starts at "bandı"
    w3 = [["Çok", 1.0, 1.4], ["kolay:", 1.4, 1.9]] + w2[2:]
    r3 = n13_say_show({"slots": [{"slot_id": 1, "clip_id": 426, "output_in": 0.0, "output_out": 5.0}]}, w3, None,
                      facts, {426: [ins]}, None, cfg, [";", ":"])
    assert r3["rows"][0]["clause"] == "bandı sök, bastır." and r3["rows"][0]["spoken"] == [2.0, 3.2]


def test_reading_hold_compares_the_untrimmed_end_and_pq13_counts_a_cut_as_breath():
    """A slot held until 4.408 whose text-system exit trims the layer to 4.308 (exit.cut 4.408) matches its hold.
    Headline gaps of 0.17 s that straddle hard cuts are fine: a cut is the breath."""
    from app.p5_render.qa import check_reading_time_hold, pq13_picture

    def head(t, a, b, k, seq, hold=None, exit_cut=None, out=(0.0, 0.0)):
        tl = {"layer": {"start": a, "end": b}, "hold": hold,
              "text_system": {"exit": {"cut": exit_cut, "gone_at": b}} if exit_cut else {}}
        return {"slot_id": k, "sequence": seq, "on_screen_text": t, "output_in": out[0], "output_out": out[1],
                "render": {"text_layer": tl}}

    held = {"held": True, "until": 4.408, "into_slot": 2, "needed_sec": 1.667}
    slots = [head("Üstünde numaran yazıyor", 0.0, 2.067, 1, 1, out=(0.0, 2.3)),
             head("Vexora telefon tutucu", 2.741, 4.308, 2, 2, held, 4.408, (2.3, 4.2)),
             {"slot_id": 3, "sequence": 2, "on_screen_text": None, "output_in": 4.2, "output_out": 5.7,
              "render": {"text_held_from_slot": 1}}]
    res, _ = check_reading_time_hold(slots, 17.468, lambda t: len(t) / 15, 1 / 30)
    assert res["pass"] is True
    slots[1]["render"]["text_layer"]["text_system"] = {}  # no exit record: the layer end must match
    assert check_reading_time_hold(slots, 17.468, lambda t: len(t) / 15, 1 / 30)[0]["pass"] is False

    cfg = QA.get("pq13_picture")
    assert cfg["max_text_coverage"] == 0.9 and cfg["cut_counts"] is True
    rep = {"slots": [head("Kucakta değil, panelde", 0.0, 2.3, 1, 1, out=(0.0, 2.403)),
                     head("Vexora telefon tutucu", 2.47, 5.237, 2, 2, out=(2.403, 5.336)),
                     head("İkisi bir arada", 5.4, 6.2, 3, 2, out=(5.336, 7.0))],
           "editing": {"boundaries": [{"kind": "cut", "d": 0.0}, {"kind": "cut", "d": 0.28}],
                       "end_card": {"start": 7.0}}}
    gaps = pq13_picture(rep, {}, cfg)["parts"]["headline_gaps"]
    # 0.17 s over a hard cut is the breath; 0.163 s across a 0.28 s transition is still short
    assert gaps["pass"] is False and gaps["breath_by_cut"][0]["between_slots"] == [0, 1]
    assert gaps["short"] == [{"between_slots": [1, 2], "gap_sec": 0.163}]
    rep["editing"]["boundaries"][1] = {"kind": "cut", "d": 0.0}
    assert pq13_picture(rep, {}, cfg)["parts"]["headline_gaps"]["pass"] is True


def test_reading_hold_accepts_an_on_word_carry_across_a_sequence_change():
    """An on-word carry crosses a sequence change by design; the hold is good when the text layer records the carry
    into that slot. A plain reading hold still stays in its sequence."""
    from app.p5_render.qa import check_reading_time_hold

    def slots(carried_into):
        ts = {"exit": {"cut": 5.586, "gone_at": 5.486}}
        if carried_into is not None:
            ts["on_word"] = {"keyword": "döner", "at": 4.485, "carried_into": carried_into}
        tl = {"layer": {"start": 4.485, "end": 5.485}, "text_system": ts,
              "hold": {"held": True, "until": 5.586, "into_slot": 1, "needed_sec": 1.101}}
        return [{"sequence": 2, "on_screen_text": "360° döner", "output_in": 3.858, "output_out": 5.572,
                 "render": {"text_layer": tl}},
                {"sequence": 3, "on_screen_text": None, "output_in": 5.572, "output_out": 7.287,
                 "render": {"text_held_from_slot": 0}}]

    need = lambda t: 1.101  # noqa: E731
    assert check_reading_time_hold(slots(1), 12.6, need, 1 / 30)[0]["pass"] is True  # carried: passes
    assert check_reading_time_hold(slots(None), 12.6, need, 1 / 30)[0]["failed"] == [0]  # plain hold: same sequence
    assert check_reading_time_hold(slots(2), 12.6, need, 1 / 30)[0]["pass"] is False  # a carry into another slot
