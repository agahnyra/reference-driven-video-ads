"""Set variety on the audio side: music lane, voice pool and SFX profile per ad of a set
(p4_planning/audio/set_voice.py); without a set ledger nothing changes (RQ2)."""

from types import SimpleNamespace

from app.core.rules import load_settings
from app.p4_planning.audio import grid, set_voice, sfx

C = set_voice.cfg()


def test_music_lane_styles_avoid_forbidden_terms():
    ml = C["music_lane"]
    banned = [w.lower() for w in load_settings("audio").get("music_generation")["forbidden_positive_terms"]]
    for words in [g["styles"] for g in ml["genres"].values()] + [e["styles"] for e in ml["energy"].values()]:
        assert not [b for w in words for b in banned if b in w.split()], words


def test_lane_bands_follow_the_grid_rule():
    # beats_per_cut 2/4/8: a median slot of 2.0 s puts 120 BPM on whole beats, 1.5 s 80, 1.75 s about 137
    assert set_voice.lane_bands_for([2.0, 2.0, 2.5, 1.5, 2.0]) == ["120-140"]
    assert set_voice.lane_bands_for([1.5, 1.5, 1.5]) == ["80-95"]
    assert set_voice.lane_bands_for([2.5, 2.5]) == []  # 96 BPM sits between the bands (in the global range)
    # a median slot of 1.5-1.7 s has no whole-beat tempo in 80-140 (2 beats under 80, 4 beats over 140);
    # the grid clamps to 80 with the global range, so the band is the clamped tempo's
    short = [1.2, 1.5, 1.6, 1.55, 1.55, 1.4, 1.55, 1.55, 2.3, 1.8, 3.5]
    assert grid.choose_grid(short)["bpm_source"] == "clamped" and grid.choose_grid(short)["bpm"] == 80.0
    assert set_voice.lane_bands_for(short) == ["80-95"] and set_voice.band_clamped(short)
    assert grid.choose_grid(short, None, None, set_voice.band_range("80-95"))["bpm"] == 80.0  # same tempo
    assert not set_voice.band_clamped([2.0, 2.0]) and not set_voice.band_clamped([2.5, 2.5])
    lane = set_voice.pick_lane([], None, short)
    assert lane["lane"]["bpm_band"] == "80-95" and "clamped" in lane["reason"]
    # a genre hint applied on a clamped band is honoured; the clamp stays a note in the reason
    hinted = set_voice.pick_lane([], "acoustic_organic", short)
    assert hinted["lane"]["genre"] == "acoustic_organic" and hinted["honoured"] is True
    assert "clamped" in hinted["reason"]
    assert set_voice.lane_bands_for([]) == list(C["music_lane"]["bpm_bands"])
    # the grid takes the band as its range; without one the global range stays (RQ2)
    assert grid.choose_grid([2.0] * 5, None, bpm_range=(120, 140))["bpm"] == 120.0
    assert grid.choose_grid([2.0] * 5) == grid.choose_grid([2.0] * 5, None, None, None)


def test_pick_lane_honours_an_unused_hint_and_falls_back_in_list_order():
    assert set_voice.pick_lane(None, "rock_indie", [2.0]) is None  # no set: the grid keeps its range
    first = set_voice.pick_lane([], "acoustic_organic", [2.0, 2.0])
    assert first["lane"] == {"genre": "acoustic_organic", "energy": "calm", "bpm_band": "120-140"}
    assert first["honoured"] is True and first["reason"] is None
    sib = [{"music_lane_used": first["lane"]}]
    again = set_voice.pick_lane(sib, {"genre": "acoustic_organic", "energy": "calm"}, [2.0, 2.0])
    assert again["honoured"] is False and "already used" in again["reason"]
    assert again["lane"]["genre"] == "electronic_pop" and again["lane"]["energy"] == "medium"
    odd = set_voice.pick_lane(sib, "polka", [2.0])
    assert odd["lane"]["genre"] == "electronic_pop" and "not listed" in odd["reason"]
    none = set_voice.pick_lane([], None, [2.5, 2.5])
    assert none["lane"]["bpm_band"] is None and none["honoured"] is None
    # every genre used: the least used, first in list order
    full = [{"music_lane": {"genre": g}} for g in C["music_lane"]["genres"]] + [{"music_lane": {"genre": "rock_indie"}}]
    assert set_voice.pick_lane(full, None, [2.0])["lane"]["genre"] == "electronic_pop"


def test_lane_in_the_music_prompt():
    lane = {"genre": "hiphop_lofi", "energy": "calm", "bpm_band": "80-95"}
    assert "lo-fi hip-hop beat" in set_voice.lane_prompt_line(lane)
    ans = {"global_styles": ["medieval folk", "plucked strings"], "negative_styles": [], "sections": []}
    assert set_voice.lane_errors(ans, lane) == ["global_styles must name this ad's genre 'lo-fi hip-hop beat' "
                                                "(set variety lane)"]
    out = set_voice.apply_lane(ans, lane, 6)
    assert out["global_styles"] == ["lo-fi hip-hop beat", "dusty drums", "relaxed", "gentle", "medieval folk",
                                    "plucked strings"]
    assert set_voice.lane_errors(out, lane) == []


def test_read_floor_from_the_n2_floor_fit_cap_and_pace():
    # tr: 5.5 / 1.05 x 1.02 for the control voice; en Brian: 4.6 / 1.08 / 0.96 x 1.02
    assert set_voice.read_floor("tr") == round(5.5 / 1.05 * 1.02, 3)
    assert set_voice.read_floor("tr", "Warm Turkish Female") == round(5.5 / 1.05 / 0.98 * 1.02, 3)
    assert set_voice.read_floor("en", "Brian") == round(4.6 / 1.08 / 0.96 * 1.02, 3)
    assert set_voice.read_floor("en", "Eric") < set_voice.read_floor("en", "Brian")


def test_pick_voice_cap_floor_and_hint():
    two_eric = [{"voice_used": "Eric"}, {"voice": "Eric"}]
    pv = set_voice.pick_voice("en", two_eric, None, 4.8, 2)
    assert pv["voice"] == "Jessica" and pv["skipped"][0]["voice"] == "Eric"
    # Brian's floor (about 4.53) is above a script estimated at 4.45 for the control voice: skipped
    hint = set_voice.pick_voice("en", [], "Brian", 4.45, 2)
    assert hint["voice"] == "Eric" and hint["honoured"] is False
    assert "read floor" in hint["skipped"][0]["reason"]
    ok = set_voice.pick_voice("en", [], "Brian", 4.7, 2)
    assert ok["voice"] == "Brian" and ok["honoured"] is True
    by_name = set_voice.pick_voice("tr", [{"voice_used": "Yunus"}, {"voice_used": "Q5n6GDIjpN0pLOlycRFT"}],
                                   "Warm Turkish Female", None, 2)
    assert by_name["voice"] == "4XsbOSxQHw4NUVaEeo2o" and "no estimate" in by_name["reason"]
    none = set_voice.pick_voice("en", [], None, 3.0, 2)
    assert none["voice"] is None and len(none["skipped"]) == 3


def test_sfx_profiles():
    assert set_voice.pick_sfx_profile([]) == {"profile": "standard", "variant_offset": 0}
    sib = [{"sfx_profile_used": "standard"}, {"sfx_profile": "punchy"}]
    assert set_voice.pick_sfx_profile(sib) == {"profile": "sparse", "variant_offset": 2}
    base = dict(load_settings("audio").get("sfx_layer"))
    assert set_voice.profiled(base, None) is base  # no set: unchanged (RQ2)
    sp = set_voice.profiled(base, "sparse", 2)
    assert sp["density_per_20s"] == [8, 9] and sp["sounds_for"]["whoosh"] == ["whip", "cold_open"]
    assert sp["sounds_for"]["impact"] == base["sounds_for"]["impact"]
    assert sp["voice"]["below_voice_peak_db"]["pop"] == 10.0 and sp["voice"]["below_voice_peak_db"]["impact"] == 5.0
    assert sp["variant_offset"] == {"whoosh": 2, "pop": 2, "click": 2, "peel": 2}
    assert set_voice.profiled(base, "standard") == base


def test_variant_offset_rotates_whooshes_not_the_impacts():
    snd = {n: [{"peak_sec": 0.05, "duration": 0.5, "id": f"{n}{i}"} for i in range(2)] for n in sfx.SOUNDS}
    snd["riser"] = [{"peak_sec": 1.5, "duration": 1.6, "id": "riser0"}]
    cfg = dict(load_settings("audio").get("sfx_layer"))
    ev = [{"t": 1.0, "kind": "whip"}, {"t": 5.0, "kind": "climax_accent"}]
    a, _ = sfx.place(ev, None, 8.0, 5.0, [], snd, cfg, None)
    b, _ = sfx.place(ev, None, 8.0, 5.0, [], snd, set_voice.profiled(cfg, "standard", 1), None)
    va, vb = {p.sound: p.variant for p in a}, {p.sound: p.variant for p in b}
    assert va["whoosh"] == "whoosh0" and vb["whoosh"] == "whoosh1"
    assert va["impact"] == vb["impact"] == "impact0"


def test_no_set_ledger_no_change():
    plan = SimpleNamespace(plan_meta={"audio": {}}, plan_id=1, brief_id=1)
    assert set_voice.ledger(plan) is None
    assert set_voice.assign_at_build(None, plan, "tr") is None
    assert set_voice.plan_siblings(None, plan) == []
    set_voice.write_ledger(plan, voice_used="Eric")
    assert plan.plan_meta["set_ledger"] == {"voice_used": "Eric"} and set_voice.ledger(plan) is None
