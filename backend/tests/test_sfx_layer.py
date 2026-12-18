"""PQ-6 / PQ-11: the code-decided SFX layer (sfx.py). The procedural pack is deterministic, licensed
(generated, own work) and level-matched; placement follows the render edit events, the climax always gets a hit,
the end card gets a riser and a hit, the CTA button a short hit, and sounds under the voiceover are lowered."""
import numpy as np
import pytest

from app.core.rules import load_settings
from app.p4_planning.audio import sfx

SR = 48000
SOUNDS = {"whoosh": {"peak_sec": 0.42, "duration": 0.7}, "impact": {"peak_sec": 0.002, "duration": 1.4},
          "riser": {"peak_sec": 1.56, "duration": 1.6}, "hit": {"peak_sec": 0.002, "duration": 0.45},
          "ding": {"peak_sec": 0.002, "duration": 0.9}}  # G4: the CTA button takes the ding


def _cfg(**kw):
    return {**load_settings("audio").get("sfx_layer"), **kw}


def test_sfx_pack_has_a_recipe_for_every_sound():
    assert set(load_settings("audio").get("sfx_pack")) >= set(sfx.SOUNDS)


@pytest.mark.parametrize("name", sfx.SOUNDS)
def test_pack_sounds_are_deterministic_and_level_matched(name):
    pack = load_settings("audio").get("sfx_pack")
    nm = pack["normalise"]
    x, pk = sfx.render_sound(name, pack, SR)
    y, _ = sfx.render_sound(name, pack, SR)
    assert np.array_equal(x, y) and x.shape == (int(pack[name]["dur"] * SR), 2)
    assert float(np.abs(x).max()) <= 10 ** (nm["peak_dbfs"] / 20) + 1e-6
    w = int(nm["window_sec"] * SR)
    rms = np.sqrt(np.convolve(x.mean(axis=1) ** 2, np.ones(w) / w, mode="valid").max())
    assert 20 * np.log10(rms) <= nm["rms_dbfs"] + 0.05  # at the level, lower only when the peak limit applies
    assert np.abs(x[-5:]).max() < 1e-3  # no click at the end
    assert 0 <= pk < pack[name]["dur"]


def test_whoosh_peaks_late_and_riser_at_its_end():
    pack = load_settings("audio").get("sfx_pack")
    assert sfx.render_sound("whoosh", pack, SR)[1] == pytest.approx(pack["whoosh"]["peak_share"] * 0.7, abs=0.12)
    assert sfx.render_sound("riser", pack, SR)[1] > 0.85 * pack["riser"]["dur"]


def test_placement_follows_the_edit_events():
    ev = [{"t": 2.0, "kind": "cut"}, {"t": 4.0, "kind": "whip"}, {"t": 9.4, "kind": "climax_accent"},
          {"t": 13.0, "kind": "zoom"}, {"t": 15.6, "kind": "cta_button"}]
    placed, info = sfx.place(ev, 15.0, 17.0, 9.0, [], SOUNDS, _cfg())
    got = [(p.kind, p.sound, p.t) for p in placed]
    assert ("whip", "whoosh", 4.0) in got and ("zoom", "whoosh", 13.0) in got
    assert ("climax_accent", "impact", 9.4) in got
    assert ("end_card", "riser", 15.0) in got and ("end_card", "impact", 15.0) in got
    assert ("cta_button", "ding", 15.6) in got
    assert not any(p.kind == "cut" for p in placed)  # plain cuts ride on the music
    w = next(p for p in placed if p.kind == "whip")
    assert w.start == pytest.approx(4.0 - 0.42)  # the whoosh's loudest moment sits on the cut
    r = next(p for p in placed if p.sound == "riser")
    assert r.end == pytest.approx(15.0) and r.start == pytest.approx(13.4)
    assert info["placed"] == len(placed)


def test_climax_always_gets_a_hit():
    placed, _ = sfx.place([{"t": 3.0, "kind": "cut"}], None, 12.0, 8.2, [], SOUNDS, _cfg(gap_fill={}))
    assert [(p.kind, p.sound, p.t) for p in placed] == [("climax_start", "impact", 8.2)]
    placed, _ = sfx.place([], None, 12.0, 8.2, [], SOUNDS, _cfg(climax_fallback=False))
    assert placed == []


def test_close_moments_keep_the_higher_priority_sound_and_voice_lowers_levels():
    cfg = _cfg()
    ev = [{"t": 6.0, "kind": "whip"}, {"t": 6.1, "kind": "impact"}]
    placed, info = sfx.place(ev, None, 10.0, None, [(5.0, 7.0)], SOUNDS, cfg)
    assert [p.sound for p in placed] == ["impact"] and info["skipped"][0]["sound"] == "whoosh"
    assert placed[0].under_voice and placed[0].level_db == cfg["levels_db"]["impact"] + cfg["under_voice_db"]
    # nothing after the end card except the CTA hit; the cap holds
    placed, _ = sfx.place([{"t": 11.0, "kind": "whip"}], 10.0, 12.0, None, [], SOUNDS,
                          _cfg(max_per_video=1, density_per_20s=None))  # the fixed cap (G4 scales it by length)
    assert [p.sound for p in placed] == ["impact"]


def test_pack_files_and_audio_file_rows(db):
    from app.core import storage
    from app.p4_planning.audio.service import require_license

    pack = sfx.ensure_pack(db)
    assert set(pack) == set(sfx.SOUNDS)
    for name, v in pack.items():
        af = v["audio_file"]
        assert af.type == "sfx" and af.license == "generated"
        assert af.source.startswith(f"code:{sfx.CODE_VERSION}:{name}")
        require_license(af)  # R9
        assert storage.abspath(af.file_path).exists() and v["duration"] > 0
    again = sfx.ensure_pack(db)
    assert {n: v["audio_file"].audio_file_id for n, v in again.items()} == \
        {n: v["audio_file"].audio_file_id for n, v in pack.items()}


def test_headline_slams_are_secondary_accents():
    """Four headline slams, a whip, the climax accent and the CTA button. The reward and the end card keep the
    strongest hits; slams sit lower, stay clear of them, and the first-frame slam is skipped (its lead-in would start
    before 0 s)."""
    cfg = _cfg()
    sec = cfg["secondary"]
    ev = [{"t": t, "kind": "headline_slam"} for t in (0.0, 4.6, 7.65, 12.0)]
    ev += [{"t": 9.3, "kind": "whip"}, {"t": 10.033, "kind": "climax_accent"}, {"t": 13.48, "kind": "cta_button"}]
    sounds = {**SOUNDS, "impact": [{"id": "best", "peak_sec": 0.024, "duration": 1.5},
                                   {"id": "next", "peak_sec": 0.076, "duration": 2.0}]}
    placed, rep = sfx.place(ev, 12.98, 15.0, 9.5, [], sounds, cfg)
    by = {(p.kind, p.t): p for p in placed}
    climax, ec = by[("climax_accent", 10.033)], by[("end_card", 12.98)]
    assert climax.variant == "best" and climax.level_db == cfg["levels_db"]["impact"]
    slams = [p for p in placed if p.kind == "headline_slam"]
    assert [p.t for p in slams] == [4.6, 7.65]
    assert all(p.level_db == cfg["levels_db"]["impact"] + sec["level_offset_db"] for p in slams)
    assert ec.level_db > slams[0].level_db
    why = {(s["kind"], s["t"]): s["reason"] for s in rep["skipped"]}
    assert why[("headline_slam", 0.0)] == "lead-in before 0 s"
    assert why[("headline_slam", 12.0)] == "too close to end_card"


def test_a_hit_on_a_spoken_word_steps_back_and_one_between_words_does_not():
    """A sound whose loud part overlaps a spoken word (e.g. an end-card impact on the CTA's last word) is lowered by
    on_word_db instead of under_voice_db, never by both; a hit in the gap between words is not."""
    cfg = _cfg(climax_fallback=False, density_per_20s=None)  # 5 s: the G4 length-scaled cap would be 3
    words = [(1.0, 1.4), (1.5, 2.0), (3.0, 3.6)]
    speech = [(1.0, 3.6)]
    ev = [{"t": 1.6, "kind": "climax_accent"}, {"t": 2.2, "kind": "whip"}]
    placed, _ = sfx.place(ev, 3.2, 5.0, None, speech, SOUNDS, cfg, words)
    by = {p.kind: p for p in placed}
    imp, wh, riser = by["climax_accent"], by["whip"], next(p for p in placed if p.sound == "riser")
    assert imp.on_word and imp.level_db == cfg["levels_db"]["impact"] + cfg["on_word_db"]  # not stacked
    assert not wh.on_word and wh.level_db == cfg["levels_db"]["whoosh"] + cfg["under_voice_db"]
    assert riser.on_word  # its last word_window_sec before the end card (2.9-3.2) overlaps the word at 3.0
    assert not sfx.place(ev, 3.2, 5.0, None, speech, SOUNDS, cfg)[0][0].on_word  # no words: line-level only


def test_a_flash_gets_a_light_hit_unless_a_sound_is_already_there():
    """A white flash on the picture is heard. A lone flash takes the hit sound as a secondary accent; a flash on the
    climax impact keeps the impact only."""
    cfg = _cfg()
    assert "flash" in cfg["sounds_for"]["hit"] and "flash" in cfg["secondary"]["kinds"]
    ev = [{"t": 4.2, "kind": "flash"}, {"t": 10.0, "kind": "climax_accent"}, {"t": 10.0, "kind": "flash"}]
    placed, rep = sfx.place(ev, None, 15.0, 9.5, [], SOUNDS, cfg)
    flashes = [p for p in placed if p.kind == "flash"]
    assert [(p.t, p.sound) for p in flashes] == [(4.2, "hit")]
    assert flashes[0].level_db == cfg["levels_db"]["hit"] + cfg["secondary"]["level_offset_db"]
    assert {(s["kind"], s["t"]) for s in rep["skipped"]} == {("flash", 10.0)}


def test_gap_fill_puts_a_sound_on_a_visible_cut_and_keeps_the_density_cap():
    # N-7: no sound in the hook for 2.7 s; a hard cut inside a long stretch gets a soft whoosh
    snd = {**SOUNDS, "pop": {"peak_sec": 0.001, "duration": 0.11}, "peel": {"peak_sec": 0.36, "duration": 0.45}}
    ev = [{"t": 1.5, "kind": "cut"}, {"t": 2.7, "kind": "peel"}, {"t": 5.0, "kind": "impact"},
          {"t": 6.2, "kind": "cut"}, {"t": 7.4, "kind": "text_pop"}, {"t": 9.2, "kind": "cut"}]
    placed, info = sfx.place(ev, 10.0, 12.0, None, [], snd, _cfg())
    got = [(p.kind, p.t) for p in placed]
    assert ("cut", 1.5) in got and info["gap_fill"]["longest_gap_sec"] <= 2.5
    fill = next(p for p in placed if p.kind == "cut")
    assert fill.sound == "whoosh" and fill.level_db == pytest.approx(
        _cfg()["levels_db"]["whoosh"] + _cfg()["gap_fill"]["level_offset_db"])
    # the cap (density max scaled to the length) holds with the fills: 30 pops in 10 s, 6 allowed
    many = [{"t": 0.3 + 0.32 * k, "kind": "text_pop"} for k in range(30)]
    placed, info = sfx.place(many, None, 10.0, None, [], snd, _cfg())
    assert len(placed) <= info["limit"] == 6


def test_longest_gap_counts_a_riser_from_its_start():
    ws = [sfx.Placement("cut", "whoosh", 0.5 + 2.0 * k, 0.1 + 2.0 * k, 0.8 + 2.0 * k, -6.0, False) for k in range(7)]
    r = sfx.Placement("end_card", "riser", 17.0, 14.9, 17.0, -6.0, False)
    assert sfx._longest_gap(ws + [r], 17.0)[2] == pytest.approx(2.4)   # 12.5 -> the riser's start, not its end


def test_storyboard_intents_land_on_words_and_visible_moments():
    # N-7: the storyboard asks for sounds the edit's events do not carry
    ic = _cfg()["intents"]
    intents = {"1038": "soft whoosh in at 0.0, light click on 'koy'", "1041": "two soft taps on the wiggle",
               "1040": "whoosh on the turn", "1045": "soft riser into the end card; button pop on the card"}
    slots = [(1038, 0.0, 2.4), (1040, 5.3, 7.8), (1041, 7.8, 11.2), (1045, 15.5, 20.0)]
    words = [["Telefonu", 0.15, 0.6], ["panele", 1.4, 1.8], ["koy.", 1.85, 2.1]]
    events = [{"kind": "cut", "t": 5.3}, {"kind": "zoom", "t": 6.4}, {"kind": "action_punch", "t": 9.4}]
    ev, notes = sfx.intent_events(intents, slots, words, events, ic)
    got = {(e["slot_id"], e["sound"], e["t"]) for e in ev}
    assert got == {(1038, "whoosh", 0.0), (1038, "click", 1.85), (1040, "whoosh", 6.4), (1041, "click", 9.4)}
    assert notes == []                                                    # the end-card clauses are left out
    ev, notes = sfx.intent_events({"1041": "two soft taps on the wiggle"}, [(1041, 7.8, 11.2)], words, [], ic)
    assert ev == [] and notes[0]["why"].startswith("no spoken word or visible")   # never placed at random
    ev, _ = sfx.intent_events({"1042": "peel 'zip'"}, [(1042, 11.2, 12.4)], words,
                              [{"kind": "motion_peak", "t": 11.9}], ic)     # a quoted sound name: the motion peak
    assert [(e["sound"], e["t"]) for e in ev] == [("peel", 11.9)]
    snd = {**SOUNDS, "pop": {"peak_sec": 0.001, "duration": 0.11}, "click": {"peak_sec": 0.001, "duration": 0.1}}
    placed, _ = sfx.place([{"kind": "intent", "sound": "click", "t": 9.4}, {"kind": "text_pop", "t": 9.5}], None,
                          12.0, None, [], snd, _cfg())
    assert [(p.kind, p.sound) for p in placed][0] == ("intent", "click")   # the intent goes first


def test_gap_fill_aims_under_the_limit_and_uses_render_motion_peaks():
    """A gap just over the QA limit (2.51 s against 2.5) must be filled: the fill aims at target_gap_sec, below the
    limit, and the measured motion peaks from the render are visible moments for it."""
    cfg = _cfg()
    fc = cfg["gap_fill"]
    assert fc["target_gap_sec"] < fc["max_gap_sec"] and "motion_peak" in fc["sounds_for"]
    snd = {**SOUNDS, "pop": {"peak_sec": 0.001, "duration": 0.11}}
    ev = [{"t": 1.96, "kind": "text_pop"}, {"t": 4.367, "kind": "impact"}, {"t": 3.2, "kind": "motion_peak"},
          {"t": 6.6, "kind": "text_pop"}]
    placed, info = sfx.place(ev, 8.0, 10.0, None, [], snd, cfg)
    assert ("motion_peak", 3.2) in [(p.kind, p.t) for p in placed]       # 2.41 s: over the aim, under the limit
    assert info["gap_fill"]["longest_gap_sec"] <= fc["target_gap_sec"]


def test_gap_fill_readmits_a_press_the_density_cap_skipped():
    """A press click skipped by the density cap can leave a long stretch with no cut, freeze or motion peak; gap fill
    brings the press back and the cap trim keeps the density."""
    cfg = _cfg()
    assert "press" in cfg["gap_fill"]["readmit_kinds"]
    snd = {**SOUNDS, "pop": {"peak_sec": 0.001, "duration": 0.11}, "click": {"peak_sec": 0.001, "duration": 0.1}}
    # intents fill the cap (12 per 20 s -> 6 in 10 s) away from the 2.0-5.0 s stretch; the press sits inside it
    ev = [{"kind": "intent", "sound": "pop", "t": t} for t in (0.3, 1.0, 1.7, 5.1, 5.8, 6.5, 7.2)]
    ev += [{"kind": "press", "t": 3.6}]
    placed, info = sfx.place(ev, 8.0, 10.0, None, [], snd, cfg)
    assert ("readmit", "click", 3.6) in [(p.kind, p.sound, p.t) for p in placed]
    assert info["gap_fill"]["longest_gap_sec"] <= cfg["gap_fill"]["target_gap_sec"] and len(placed) <= info["limit"]
    off = {**cfg, "gap_fill": {**cfg["gap_fill"], "readmit_kinds": []}}            # without it the gap stays
    placed, info = sfx.place(ev, 8.0, 10.0, None, [], snd, off)
    assert info["gap_fill"]["longest_gap_sec"] > cfg["gap_fill"]["max_gap_sec"]


def test_the_cap_trim_may_use_the_hard_gap_limit_when_the_aim_leaves_no_room():
    """13 sounds against a cap of 12, where the only removable one opens a 2.31 s gap against the 2.3 s aim. The
    density cap is a hard QA limit, so a removal that stays under max_gap_sec is taken."""
    cfg = _cfg()
    fc = cfg["gap_fill"]
    snd = {**SOUNDS, "pop": {"peak_sec": 0.001, "duration": 0.11}}
    # six intents fill the cap (12 per 20 s -> 6 in 10.6 s) around a 3.5 s stretch with a press in
    # it; the re-admitted press makes 7, and every removal that keeps the gaps short opens 2.32-2.44 s
    ev = [{"kind": "intent", "sound": "pop", "t": t} for t in (1.2, 2.36, 3.52, 7.0, 8.16, 9.32)]
    ev += [{"kind": "press", "t": 5.25}]
    snd = {**snd, "click": {"peak_sec": 0.001, "duration": 0.1}}
    placed, info = sfx.place(ev, None, 10.6, None, [], snd, cfg)
    assert ("readmit", 5.25) in [(p.kind, p.t) for p in placed]
    assert len(placed) <= info["limit"] == 6
    assert fc["target_gap_sec"] < info["gap_fill"]["longest_gap_sec"] <= fc["max_gap_sec"]
