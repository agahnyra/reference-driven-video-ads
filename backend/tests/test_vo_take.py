"""One continuous voiceover read instead of robotic fragments: the whole
script is one TTS take cut at its own pauses into slot groups and placed with J/L overhang; the music ducks under
the spoken words (breaths lift it) and less in the narrated climax; SFX levels are not stacked; the voice is
chosen by its ElevenLabs id from config and separate lines get their neighbours' text."""
import statistics
from types import SimpleNamespace as NS

import pytest

from app.core.rules import load_settings
from app.p4_planning.audio import music_edit as me
from app.p4_planning.audio import voiceover as vomod
from app.p4_planning.audio.subtitles import Word

ORDER = {11: 0, 12: 1, 13: 2, 14: 3}
BY_NUM = {1: 11, 2: 12, 3: 13, 4: 14}


def _lines():
    return [{"slot_id": 12, "slot": 2, "text": "Yolda telefonun hep önünde"},
            {"slot_id": 11, "slot": 1, "text": "Navigasyon kayıyor mu?"},
            {"slot_id": 14, "slot": 4, "text": "Hemen sipariş ver!"}]


def test_groups_from_slot_lines_in_timeline_order():
    g, notes = vomod.take_groups(_lines(), ORDER, None, True, BY_NUM)
    assert [x.slot_id for x in g] == [11, 12, 14] and not notes
    assert g[1].text == "Yolda telefonun hep önünde." and g[0].text.endswith("?")  # a sentence end is added


def test_groups_from_planning_sentences_with_tags():
    planned = {"mode": "narration", "sentences": [
        {"i": 0, "text": "Navigasyon kayıyor mu?", "anchor": {"slot_id": 11, "kind": "start"}, "tags": ["curious"]},
        {"i": 1, "text": "Bir daha asla.", "anchor": None},
        {"i": 2, "text": "Vexora ile tek elle tak.", "anchor": {"slot_id": 12, "kind": "start"},
         "tags": ["[excited]"]}]}
    g, notes = vomod.take_groups(_lines(), ORDER, planned, True, BY_NUM)
    assert [x.slot_id for x in g] == [11, 12] and not notes  # the unanchored sentence flows on in group 1
    assert g[0].spoken == "[curious] Navigasyon kayıyor mu? Bir daha asla."
    assert g[0].text == "Navigasyon kayıyor mu? Bir daha asla." and g[1].text == "Vexora ile tek elle tak."
    assert g[1].spoken.startswith("[excited]")
    flat, _ = vomod.take_groups(_lines(), ORDER, planned, False, BY_NUM)  # a model without tags: plain text
    assert "[" not in flat[0].spoken + flat[1].spoken
    for bad in ({"mode": "narration", "sentences": [{"text": "B", "anchor": {"slot_id": 12}},
                                                   {"text": "A", "anchor": {"slot_id": 11}}]},   # out of order
                {"mode": "narration", "sentences": [{"text": "A", "anchor": None}]}):            # unanchored first
        g2, notes2 = vomod.take_groups(_lines(), ORDER, bad, True, BY_NUM)
        assert [x.slot_id for x in g2] == [11, 12, 14] and notes2                               # the lines are read
    per_slot = {"mode": "per_slot", "sentences": planned["sentences"]}
    assert [x.slot_id for x in vomod.take_groups(_lines(), ORDER, per_slot, True, BY_NUM)[0]] == [11, 12, 14]


def _take():
    # three groups: 2 words, 3 words, 1 word; pauses 0.6 s and 0.1 s
    ws = [("a", 0.1, 0.4), ("b", 0.45, 0.9), ("c", 1.5, 1.8), ("d", 1.85, 2.1), ("e", 2.15, 2.5), ("f", 2.6, 3.0)]
    words = [Word(*w) for w in ws]
    groups = [vomod.TakeGroup(1, "a b", "a b"), vomod.TakeGroup(2, "c d e", "c d e"), vomod.TakeGroup(3, "f", "f")]
    return words, groups


def test_split_cuts_at_the_takes_own_pauses():
    words, groups = _take()
    segs = vomod.split_take(words, groups, 3.3, 0.08, 0.15)
    assert [(s.src_in, s.src_out) for s in segs] == [(0.02, 1.05), (1.42, 2.55), (2.55, 3.15)]
    assert segs[0].onset == pytest.approx(0.08) and segs[1].speech == pytest.approx(1.0)
    assert [w.text for w in segs[1].words] == ["c", "d", "e"] and segs[1].words[0].start == pytest.approx(0.08)
    with pytest.raises(ValueError):
        vomod.split_take(words[:-1], groups, 3.3, 0.08, 0.15)


def test_placement_flows_with_j_and_l_cuts():
    words, groups = _take()
    segs = vomod.split_take(words, groups, 3.3, 0.08, 0.15)
    # slot cuts at 0, 1.2, 2.0: the take's own pause puts group 2's first word at 1.55, past its cut + lead-in, so
    # it keeps that timing (an L-cut into slot 2); group 3 follows the take with no gap
    st = vomod.place_take(segs, [0.0, 1.2, 2.0], 0.15, 0.3, 20.0)
    first = [round(s + g.onset, 3) for s, g in zip(st, segs, strict=True)]
    assert first[0] == pytest.approx(0.15)
    assert first[1] == pytest.approx(0.15 + 1.4)          # the take's own 0.6 s pause kept: past the cut (L)
    assert st[2] == pytest.approx(st[1] + segs[1].duration)  # no gap in the take: it flows on
    # a later cut: the take would come 0.9 s early; it waits until 0.3 s before the cut (J-cut)
    st2 = vomod.place_take(segs, [0.0, 2.6, 4.0], 0.15, 0.3, 20.0)
    assert st2[1] + segs[1].onset == pytest.approx(2.6 - 0.3)
    # the end pulls the last groups back
    st3 = vomod.place_take(segs, [0.0, 1.2, 2.0], 0.15, 0.3, 3.0)
    assert st3[-1] + segs[-1].duration == pytest.approx(3.0) and st3[0] >= 0


def test_duck_follows_words_and_lifts_in_breaths():
    from app.p4_planning.audio.service import voiceover_speech

    plan = NS(plan_meta={"audio": {"voiceover_words": {"7": [["a", 0.1, 0.4], ["b", 0.5, 0.9], ["c", 1.6, 2.0]]}}})
    items = [(NS(audio_item_id=7, start_time=10.0, end_time=12.1), NS(type="voiceover")),
             (NS(audio_item_id=8, start_time=14.0, end_time=15.0), NS(type="voiceover")),
             (NS(audio_item_id=9, start_time=0.0, end_time=20.0), NS(type="music"))]
    speech, words = voiceover_speech(plan, items)
    assert speech == [(10.1, 10.9), (11.6, 12.0), (14.0, 15.0)]  # 0.1 s gap merged, the 0.7 s breath lifts
    assert words[0] == (10.1, 10.4) and len(words) == 3


def test_climax_zone_ducks_shallower():
    iv, d = me.duck_zones([(1.0, 3.0), (5.0, 9.0)], -12.0, (6.0, 8.0), -6.0)
    assert iv == [(1.0, 3.0), (5.0, 6.0), (6.0, 8.0), (8.0, 9.0)] and d == [-12.0, -12.0, -6.0, -12.0]
    g = lambda t: me.duck_gain_db(t, iv, d, 0.12, 0.35)  # noqa: E731
    assert g(2.0) == pytest.approx(-12.0) and g(7.0) == pytest.approx(-6.0) and g(4.0) == 0.0
    assert -12.0 < g(6.1) < -6.0                          # it eases out of the deeper duck
    expr = me.duck_expr(iv, d, 0.12, 0.35)
    assert expr.startswith("pow(10,min(0,") and expr.count("clip(") == 8
    assert me.duck_expr(iv[:1], [-12.0], 0.12, 0.35) == me.duck_expr(iv[:1], -12.0, 0.12, 0.35)
    assert me.duck_zones([(1.0, 2.0)], -12.0, None, -6.0) == ([(1.0, 2.0)], [-12.0])


def test_voice_by_id_from_config():
    v, warn = vomod.choose_voice(None, "tr", "fal-ai/elevenlabs/tts/eleven-v3")
    assert v == load_settings("audio").get("fal_tts")["default_voice_ids"]["tr"] and not warn
    assert vomod.choose_voice(v, "tr", "fal-ai/elevenlabs/tts/eleven-v3") == (v, [])
    assert vomod.choose_voice(None, "en", "fal-ai/elevenlabs/tts/eleven-v3")[0] == "Eric"  # no id: the preset


def test_separate_lines_get_their_neighbours_and_tags_are_not_words(monkeypatch):
    from app.p4_planning.audio import tts

    calls = []

    class Res:
        data = {"timestamps": [{"characters": list("Hemen al"), "character_start_times_seconds":
                                [0.1 * i for i in range(8)], "character_end_times_seconds":
                                [0.1 * i + 0.1 for i in range(8)]}]}
        usage = {"est_cost_usd": 0.001}

    def run(model, args, task=None, download_dir=None):
        calls.append(args)
        return Res()

    f = tts.storage.abspath("plans/0/audio/probe_x.mp3")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"x")
    monkeypatch.setattr(tts.fal_adapter, "enabled", lambda: True)
    monkeypatch.setattr(tts.fal_adapter, "run", run)
    monkeypatch.setattr(tts.fal_adapter, "audio_file", lambda res, keys: tts.storage.relpath(f))
    monkeypatch.setattr(tts, "_audio_duration", lambda p: 0.8)
    t = tts.FalTTS()
    monkeypatch.setattr(t, "model", lambda: "fal-ai/elevenlabs/tts/multilingual-v2")
    dst = tts.storage.abspath("plans/0/audio/a.mp3")
    sp = t.synthesize("Hemen al", dst, None, "tr", previous_text="Önce", next_text="Sonra")
    assert calls[-1]["previous_text"] == "Önce" and calls[-1]["next_text"] == "Sonra"
    monkeypatch.setattr(t, "model", lambda: "fal-ai/elevenlabs/tts/eleven-v3")
    f.write_bytes(b"x")
    sp = t.synthesize("[excited] Hemen al", dst.with_name("b.mp3"), None, "tr", previous_text="Önce")
    assert "previous_text" not in calls[-1] and calls[-1]["text"] == "[excited] Hemen al"  # v3: no context field
    assert [w.text for w in sp.words] == ["Hemen", "al"]
    ctx = vomod.with_context([{"slot_id": 1, "text": "A"}, {"slot_id": 2, "text": ""}, {"slot_id": 3, "text": "B"}])
    assert ctx[0]["next_text"] == "B" and ctx[1]["previous_text"] == "A" and ctx[1]["next_text"] is None
    k1 = vomod.line_key("A", "v", "m", "tr", 0.5)
    assert k1 != vomod.line_key("A", "v", "m", "tr", 0.5, ("X", None)) and k1 == vomod.line_key("A", "v", "m", "tr",
                                                                                               0.5, None)


def test_voice_led_cuts_follow_the_first_words_and_keep_the_bar_cuts():
    from app.p4_planning.audio.beats import cuts_to_voice

    grid = {"beat_sec": 0.55, "offset": 0.0}
    lengths = [2.2, 2.2, 2.2, 2.2, 2.2, 4.0]                   # cuts 2.2 4.4 6.6 8.8 11.0 (cut 5 a bar cut)
    ranges = [(1.0, 3.0)] * 5 + [(1.0, 5.0)]
    out, notes = cuts_to_voice(lengths, ranges, [9.0] * 6, {1: 1.62, 2: 4.05, 3: 7.9}, grid, {5}, 0.12)
    cuts = [round(sum(out[:k]), 3) for k in range(1, 6)]
    assert cuts[0] == 1.65                                    # 1.62 snaps to the beat at 1.65
    assert cuts[1] == 4.05                                    # no beat within 0.12 s: it stays off the grid
    assert cuts[2] == 7.05                                    # 7.9 wanted, slot 3 may be 3.0 at most: clamped
    assert cuts[4] == 11.0 and round(sum(out), 3) == 15.0     # the bar cut and the length are kept
    assert any(n.get("wanted") == 7.9 for n in notes)
    assert all(lo - 1e-6 <= x <= hi + 1e-6 for x, (lo, hi) in zip(out, ranges, strict=True))
    # audio 1.98: a stretch whose slot before the fixed cut would leave its range moves part of the way instead of
    # keeping its old cuts; the slot before the fixed cut stays at its max, the fixed cut stays
    out2, notes2 = cuts_to_voice(lengths, ranges, [9.0] * 6, {1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0}, grid, {5}, 0.12)
    assert out2 != lengths and not any("kept" in n for n in notes2)
    assert round(sum(out2[:5]), 3) == 11.0 and out2[4] == 3.0
    assert all(lo - 1e-6 <= x <= hi + 1e-6 for x, (lo, hi) in zip(out2, ranges, strict=True))


def test_the_cut_into_the_payoff_goes_to_a_grid_beat_inside_its_anchor_window():
    """The voice wants the climax cut at 13.014, between the beats 12.752 and 13.39
    (94.1 BPM); its first word at 13.609 allows cuts from 13.009 to 13.909, so the cut goes to 13.39 (12.752 would
    leave the word 0.857 s late). No beat in the window: the cut follows the voice."""
    from app.p4_planning.audio.beats import cuts_to_voice

    grid = {"beat_sec": 0.63762, "offset": 0.0}
    lengths = [1.913, 2.945, 2.21, 3.366, 1.2, 1.38, 2.548, 4.438]
    ranges = [(0.8, 5.0)] * 8
    fw = 13.609
    tc = load_settings("audio").get("voiceover")["take"]
    win = (round(fw - tc["anchor_late_sec"], 3), round(fw + tc["max_lead_sec"], 3))
    out, notes = cuts_to_voice(lengths, ranges, [9.0] * 8, {6: 13.014}, grid, set(), 0.05, {6: win})
    cut6 = round(sum(out[:6]), 3)
    assert cut6 == 13.39 and round(sum(out), 3) == round(sum(lengths), 3)
    assert any(n.get("on_beat") == 13.39 and n.get("voice") == 13.014 for n in notes)
    assert win[0] - 1e-6 <= cut6 <= win[1] + 1e-6
    narrow = (13.45, 13.6)                                    # no beat inside: the cut follows the voice
    out2, notes2 = cuts_to_voice(lengths, ranges, [9.0] * 8, {6: 13.014}, grid, set(), 0.05, {6: narrow})
    assert round(sum(out2[:6]), 3) == 13.014 and any(n.get("on_beat") is None for n in notes2)
    out3, _ = cuts_to_voice(lengths, ranges, [9.0] * 8, {6: 13.014}, grid, set(), 0.05)   # off: as before
    assert round(sum(out3[:6]), 3) == 13.014


def test_payoff_slot_mirrors_qa():
    from types import SimpleNamespace

    from app.p4_planning.audio.service import payoff_slot

    tl = [{"number": k + 1, "role": r} for k, r in enumerate(
        ["hook", "usage", "feature", "climax", "climax", "closing"])]
    plan = SimpleNamespace(plan_meta={"concept": {"concept": None}})
    assert payoff_slot(plan, tl) == 5                         # shot_rhythm payoff_role climax: its last slot
    assert payoff_slot(plan, [{"number": 1, "role": "climax"}]) is None


def test_split_take_never_cuts_before_the_last_word_of_a_short_file():
    words, groups = _take()
    segs = vomod.split_take(words, groups, 1.2, 0.08, 0.15)  # a provider file shorter than its timestamps
    assert segs[-1].src_out >= words[-1].end and all(s.src_out > s.src_in for s in segs)


def _w144():
    # a real eleven-v4 take: sentence ends and the first words after them (seconds in the take)
    return [Word("bakıyorsun?", 1.20, 1.48), Word("Dur,", 1.68, 1.96), Word("var.", 2.84, 3.12),
            Word("Bir:", 3.45, 3.68), Word("çevir.", 6.40, 6.89), Word("İki:", 6.96, 7.48),
            Word("kavrıyor.", 8.32, 9.05), Word("Yolda", 9.11, 9.36), Word("ediyor.", 11.0, 11.53),
            Word("Üç:", 11.60, 12.04), Word("görünüyor.", 13.44, 14.09), Word("Kargo", 14.15, 14.40)]


def test_stretches_cut_before_the_anchored_sentences_and_keep_n1_room():
    st = vomod.stretches_of(_w144(), [9.11, 11.6], ".?!", 0.58, 1.05, 17.68)
    assert [(x.a, x.b) for x in st] == [(0.0, 9.08), (9.08, 11.565), (11.565, 17.68)]
    assert [t for t, _ in st[0].joints] == [1.58, 3.285, 6.925, 9.08] and [t for t, _ in st[1].joints] == [11.565]
    assert all(r <= 0.58 - 0.06 * 1.05 + 1e-3 for _, r in st[0].joints[2:])        # room counts a slowed gap


def test_land_plan_absorbs_small_misses_with_the_least_change():
    # one anchor 23 ms early, the next 79 ms early; plenty of room otherwise
    x0, lo, hi = [9.979, 12.39], [10.002, 12.469], [10.902, 13.369]
    adds, bad = vomod.land_plan(x0, lo, hi, [-0.3, -0.1, -0.2], [0.8, 0.6, 0.6], -2.0, 1.0)
    assert bad is None and adds[0] == pytest.approx(0.023, abs=1e-3)
    assert adds[0] + adds[1] == pytest.approx(0.079, abs=1e-3) and adds[2] == 0.0
    # the read must also get faster to keep N-2 (the whole read may not grow): the last stretch gives it back
    adds, bad = vomod.land_plan(x0, lo, hi, [-0.3, -0.1, -0.2], [0.8, 0.6, 0.6], -2.0, 0.0)
    assert bad is None and sum(adds) == pytest.approx(0.0, abs=1e-3) and adds[2] < 0


def test_land_plan_names_the_anchor_that_cannot_land():
    adds, bad = vomod.land_plan([12.874, 15.388], [13.45, 16.2], [14.35, 17.1], [-0.1, -0.1, -0.1],
                                [0.2, 0.2, 0.2], -5.0, 5.0)
    assert adds is None and bad == 0
    adds, bad = vomod.land_plan([5.0], [5.0], [6.0], [-0.1, -0.1], [0.5, 0.5], -1.0, -0.5)   # the end is too close
    assert adds is None and bad == 1
    adds, bad = vomod.land_plan([2.0, 4.0], [2.0, 6.0], [3.0, 7.0], [-0.1] * 3, [0.5] * 3, -9.0, 9.0)
    assert adds is None and bad == 1                                 # the second anchor is the one out of reach


def test_realize_fills_pauses_first_then_slows():
    st = [vomod.Stretch(0.0, 4.0, [(1.0, 0.3), (2.0, 0.1)]), vomod.Stretch(4.0, 8.0, [])]
    ratios, pauses = vomod.realize(st, [0.6, -0.2], 0.002)
    assert pauses == [(1.0, 0.3), (2.0, 0.1)] and ratios == [pytest.approx(1.05), pytest.approx(0.95)]
    assert vomod.realize(st, [0.004, 0.0], 0.002)[0] == [1.0, 1.0]                   # a pause takes it, no stretch


def test_land_stretches_and_moves_the_words(tmp_path):
    import subprocess

    import soundfile as sf

    from app.p4_planning.audio.tts import Speech

    src = tmp_path / "t.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=f=200:d=4:sample_rate=22050",
                    str(src)], check=True)
    sp = Speech(src, 4.0, [Word("Bir.", 0.1, 1.9), Word("İki.", 2.1, 3.9)], "v", "m")
    st = [vomod.Stretch(0.0, 2.0, [(2.0, 0.4)]), vomod.Stretch(2.0, 4.0, [])]
    out = vomod.land(sp, st, [1.0, 1.05], [(2.0, 0.4)], tmp_path / "l.wav")
    y, sr = sf.read(str(out.path))
    assert abs(len(y) / sr - (2.0 + 0.4 + 2.1)) < 0.03 and out.duration == pytest.approx(len(y) / sr, abs=1e-3)
    assert out.words[0].end == 1.9 and out.words[1].start == pytest.approx(2.4 + 0.1 * 1.05, abs=0.01)
    assert abs(y[int(2.05 * sr):int(2.35 * sr)]).max() == 0                          # the added pause is silent


def _solve_case(cuts, total=20.0, tempo=None, texts=None, lang="tr"):
    from types import SimpleNamespace as NS

    from app.p4_planning.audio.service import _land_solve

    words, groups = [], []
    t = 0.1
    for k in range(4):                     # 4 sentences of 2 words (12 syllables, about 5.8 / s), 0.08 s apart
        words += [Word("aaaaaa", t, t + 0.9), Word("eeeeee.", t + 1.0, t + 2.0)]
        groups.append(vomod.TakeGroup(10 + k, "aaaaaa eeeeee.", "aaaaaa eeeeee."))
        t += 2.08
    take = NS(words=words, duration=round(t, 3))
    segs = vomod.split_take(words, groups, take.duration, 0.08, 0.15)
    tl = [{"slot": NS(slot_id=10 + k, on_screen_text=(texts or {}).get(k + 1)), "number": k + 1, "start": c}
          for k, c in enumerate(cuts)]
    tc = load_settings("audio").get("voiceover")["take"]
    vo = load_settings("audio").get("voiceover")
    t0 = vo["lead_in_sec"] - (segs[0].src_in + segs[0].onset)
    return _land_solve(tl, take, segs, t0, total, vo, tc, lang, None, tempo), t0, segs


def test_land_solve_one_item_split_or_widened():
    # the read reaches sentences 2-4 at about 2.2, 4.3, 6.4 s
    fin, t0, segs = _solve_case([0.0, 2.3, 4.5, 6.7])
    assert fin["mode"] == "one item" and fin["split"] is None
    # sentence 3's cut is 3 s later than the read: no pause or 5 % stretch gets there, so one split there
    fin, t0, segs = _solve_case([0.0, 2.3, 7.5, 9.6])
    assert fin["mode"].startswith("split at slot 12") and fin["split"] == 1
    assert 7.2 <= fin["target"] <= 8.1


def test_a_headline_sentence_is_not_aimed_later_than_its_read():
    # sentence 2 is read 0.17 s after its cut, sentences 3 and 4 far before theirs; the read_offsets aim (their
    # median offset) would push sentence 2 to its window's late edge, too late for its headline
    tc = load_settings("audio").get("voiceover")["take"]
    assert tc["land"]["aim"] == "read_offsets" and tc["land"]["headline_no_later_than_read"] is True
    cuts = [0.0, 2.05, 5.0, 7.1]

    def second(texts):
        fin, t0, segs = _solve_case(cuts, texts=texts)
        x0 = t0 + segs[1].src_in + segs[1].onset
        return x0, x0 + fin["shift"][0]
    x0, plain = second(None)
    assert plain > cuts[1] + 0.5                                         # without a headline: the late edge
    x0, texted = second({2: "Panele kurulur"})
    assert texted <= max(x0, cuts[1] + tc["cut_lead_sec"]) + 1e-3      # with one: no later than its own read
    fin, _, _ = _solve_case(cuts, texts={2: "Panele kurulur"})
    assert fin["mode"] == "one item"                                    # the later anchors still land


def test_english_speed_up_is_capped_in_total():
    # for en the tempo fit times the landing stretch stays within 1.10 (the rate probe heard 1.08); tr keeps its
    # own limit (fit 1.05 / (1 - max_stretch)). A read too long for the video: every stretch is sped up as far as
    # it may go
    tf_en = load_settings("audio").get("voiceover_delivery")["tempo_fit"]["by_lang"]["en"]
    assert tf_en["max_total_ratio"] == 1.1 and tf_en["max_ratio"] == 1.08
    cuts = [0.0, 1.9, 3.8, 5.7]
    tempo = {"ratio": 1.08, "target": 5.05}

    def fastest(lang):
        fin, _, _ = _solve_case(cuts, total=8.0, tempo=tempo, lang=lang)
        st = fin["stretches"]
        return fin, max((x.b - x.a) / max(1e-6, (x.b - x.a) + a) for x, a in zip(st, fin["adds"] or [], strict=False))
    en, top_en = fastest("en")
    tr, top_tr = fastest("tr")
    assert top_en <= 1.1 + 1e-3                    # never past the English cap
    assert top_tr > 1.1                            # Turkish keeps the stretch on top of the fit, as before


def test_one_pass_folds_the_tempo_fit_into_the_landing():
    # the read (about 5.8 syllables / s) lands at the fit's target rate first; a stretch may be sped up by the fit
    # ratio times 1 - max_stretch, never by both in two passes
    fin, _, _ = _solve_case([0.0, 2.3, 4.5, 6.7], tempo={"ratio": 1.05, "target": 5.6})
    assert fin["mode"] == "one item" and fin["rate_floor"] == 5.6 and fin["tempo_ratio"] == 1.05
    # without a tempo fit the speed-up stays within max_stretch
    lo_plain = _solve_case([0.0, 2.3, 4.5, 6.7])[0]
    assert lo_plain["tempo_ratio"] == 1.0


def test_land_plan_aims_at_preferred_offsets_within_bounds():
    # N-3: least change puts three anchors on the window edge; with pref each lands as near its own target
    x0, lo, hi = [9.979, 12.39, 13.43], [10.002, 12.469, 13.636], [10.902, 13.369, 14.536]
    adds, _ = vomod.land_plan(x0, lo, hi, [-0.3] * 4, [0.8] * 4, -2.0, 2.0)
    at = [x + sum(adds[:k + 1]) for k, x in enumerate(x0)]
    assert [round(a - b, 3) for a, b in zip(at, lo, strict=True)] == [0.0, 0.0, 0.0]          # all on the edge
    pref = [0.446] * 3   # the as-read offsets (-0.323, -0.379, -0.506) moved so their median sits 0.067 after the cut
    adds, _ = vomod.land_plan(x0, lo, hi, [-0.3] * 4, [0.8] * 4, -2.0, 2.0, pref)
    at = [x + sum(adds[:k + 1]) for k, x in enumerate(x0)]
    assert at == pytest.approx([x + p for x, p in zip(x0, pref, strict=True)], abs=1e-3)
    off = [a - c for a, c in zip(at, [10.302, 12.769, 13.936], strict=True)]
    assert min(abs(a - b) for a, b in zip(off, off[1:], strict=False)) > 0.034               # no repeated offset


def test_voice_led_cuts_keep_the_reads_own_offsets():
    # N-3: moved cuts must not all sit exactly cut_lead_sec before their sentence, or the offsets repeat
    import statistics

    from app.p4_planning.audio import service as svc

    tc = load_settings("audio").get("voiceover")["take"]
    firsts = [2.47, 5.403, 7.91, 11.297, 13.669, 15.537]
    cuts = [2.165, 5.258, 7.468, 10.202, 12.782, 15.001]
    leads = svc.voice_led_leads(firsts, cuts, tc)
    assert statistics.pstdev(leads) >= 0.1
    run = best = 1
    for a, b in zip(leads, leads[1:], strict=False):                                  # QA repeats: run <= 2
        run = run + 1 if abs(a - b) <= 0.034 else 1
        best = max(best, run)
    assert best <= 2
    assert all(-tc["max_lead_sec"] <= x <= tc["anchor_late_sec"] for x in leads)      # inside the window
    assert sorted(range(6), key=lambda i: leads[i]) == sorted(range(6), key=lambda i: firsts[i] - cuts[i])
    assert svc.voice_led_leads(firsts, cuts, {**tc, "voice_led_spread_sec": 0}) == [tc["cut_lead_sec"]] * 6


def test_n3_hold_spreads_the_offsets_of_the_free_cuts():
    """Offsets after a re-land with std 0.095 against the 0.1 aim. The cuts led by
    their own sentence (1.913, 4.784, 7.014, 10.344, 15.562) may move inside their windows; the follow cut, the
    payoff J-cut stay. The spread reaches the aim with the fewest moves; a cut at its bound does not move."""
    from app.p4_planning.audio.service import spread_offsets

    xs = [0.067, 0.219, 0.019, 0.021, -0.027, -0.117, -0.007]
    free = {0: (-0.3, 0.6), 1: (-0.3, 0.6), 2: (-0.3, 0.6), 3: (-0.3, 0.6), 6: (-0.3, 0.6)}
    new = spread_offsets(xs, free, 0.13, 0.005)
    assert statistics.pstdev(new) >= 0.13 and new[4:6] == xs[4:6]
    assert new[1] > xs[1] and sum(abs(a - b) > 1e-6 for a, b in zip(xs, new, strict=True)) <= 2
    tight = {1: (-0.3, 0.219)}       # at its upper bound: the next best cut moves instead, or nothing
    got = spread_offsets(xs, tight, 0.13, 0.005)
    assert got[1] <= 0.219
    assert spread_offsets(xs, {}, 0.13, 0.005) == xs



def test_break_runs_moves_one_cut_of_a_repeating_run():
    """Offsets -0.093 / -0.098 / -0.096 at 11.402 / 12.782 (climax, fixed) / 15.303 s are a run of 3.

    QA allows runs of at most 2 within same_tol_sec 0.034, even when the spread passes."""
    from app.p4_planning.audio.service import _runs, break_runs

    xs = [-0.1, 0.26, -0.167, -0.053, -0.093, -0.098, -0.096]
    assert max(n for _, n in _runs(xs, 0.034)) == 3
    free = {1: (-0.3, 0.3), 6: (-0.3, 0.2)}           # the climax (index 5) and 11.402 (index 4) cannot move
    new = break_runs(xs, free, 0.034, 2, 0.02)
    assert max(n for _, n in _runs(new, 0.034)) <= 2 and new[:6] == xs[:6]
    assert abs(new[6] - xs[5]) > 0.034 and abs(new[6] - xs[6]) == pytest.approx(0.034 + 0.02 - 0.002, abs=1e-3)
    assert break_runs(xs, {}, 0.034, 2, 0.02) == xs                 # nothing movable: unchanged
    tight = {6: (-0.12, -0.08)}                        # a window too narrow for the move: the run stays
    assert break_runs(xs, tight, 0.034, 2, 0.02) == xs


def test_the_take_reads_planning_punctuation_as_written():
    """The take reads the planned punctuation as written (R8).

    Adding "." to every sentence not ending in . ! ? … : ; produced reads like "yapışır,." and a full stop between
    "keep moving" and "and find the exit". A comma or dash stays as written, a sentence running into a lower-case
    next one stays open, and only a sentence ending on a letter before a capital (or the last one) is closed.
    Separate lines are passed as written."""
    planned = {"mode": "narration", "sentences": [
        {"text": "Telefon tutucu panele yapışır,", "anchor": {"slot_id": 11, "kind": "start"}},
        {"text": "ve döner, tam tur —", "anchor": None},
        {"text": "Wolves hunt your route so keep moving", "anchor": {"slot_id": 12, "kind": "start"}},
        {"text": "and find the exit", "anchor": None},
        {"text": "Üç, ücretsiz kargo var, üstelik", "anchor": {"slot_id": 14, "kind": "start"}},
        {"text": "kapıda ödeme; hemen sipariş ver", "anchor": None}]}
    g, notes = vomod.take_groups(_lines(), ORDER, planned, False, BY_NUM)
    assert not notes
    assert g[0].text == "Telefon tutucu panele yapışır, ve döner, tam tur —"
    assert g[1].text == "Wolves hunt your route so keep moving and find the exit."
    assert g[2].text == "Üç, ücretsiz kargo var, üstelik kapıda ödeme; hemen sipariş ver."
    assert [x.spoken for x in g] == [x.text for x in g]
    # a sentence on a letter before a capital is still closed
    two = {"mode": "narration", "sentences": [{"text": "Bir daha asla", "anchor": {"slot_id": 11, "kind": "start"}},
                                              {"text": "Vexora ile tak", "anchor": {"slot_id": 12, "kind": "start"}}]}
    assert [x.text for x in vomod.take_groups(_lines(), ORDER, two, False, BY_NUM)[0]] == ["Bir daha asla.",
                                                                                         "Vexora ile tak."]
    # separate lines (no take): each line's text as written, with its neighbours as context
    sep = vomod.with_context([{"slot_id": 11, "text": "yapışır,"}, {"slot_id": 12, "text": "keep moving"}])
    assert [x["text"] for x in sep] == ["yapışır,", "keep moving"] and sep[1]["previous_text"] == "yapışır,"
