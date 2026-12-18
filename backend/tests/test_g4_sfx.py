"""G4 SFX: palette, levels against the voice,
word-gap shift, the CTA ding never dropped, density per 20 s, N-7 report; music levels with a voiceover."""

from types import SimpleNamespace

import numpy as np

from app.core.rules import load_settings
from app.p4_planning.audio import sfx

SND = {n: {"peak_sec": 0.05, "duration": 0.5, "id": n} for n in sfx.SOUNDS}
SND["riser"] = {"peak_sec": 1.5, "duration": 1.6, "id": "riser"}


def _cfg():
    return dict(load_settings("audio").get("sfx_layer"))


def test_palette_sounds_synthesise():
    pack = load_settings("audio").get("sfx_pack")
    for name in ("click", "pop", "ding", "peel"):
        x, pk = sfx.render_sound(name, pack, 48000)
        assert x.shape[1] == 2 and np.isfinite(x).all() and 0 <= pk <= pack[name]["dur"]
        assert np.abs(x).max() <= 10 ** (pack["normalise"]["peak_dbfs"] / 20) + 1e-6


def test_levels_hang_off_the_voice_peak():
    cfg = _cfg()
    ev = [{"t": 2.0, "kind": "text_pop"}, {"t": 5.0, "kind": "whip"}, {"t": 8.0, "kind": "climax_accent"}]
    placed, info = sfx.place(ev, None, 20.0, 8.0, [(1.0, 9.0)], SND, cfg, [(0.1, 0.2)], voice_peak_db=-10.0)
    by = {p.sound: p for p in placed}
    below = cfg["voice"]["below_voice_peak_db"]
    ref = cfg["voice"]["sfx_ref_dbfs"]
    assert by["pop"].level_db == round(-10.0 - below["pop"] - ref, 2) and by["pop"].vs_voice_db == -9.0
    assert by["whoosh"].vs_voice_db == -11.0 and by["impact"].vs_voice_db == -5.0
    assert info["n7"]["sfx_per_20s"] == 3.0 and info["n7"]["sfx_min_vs_voice_db"] == -11.0
    # no voiceover: the fixed levels stay (RQ2)
    old, _ = sfx.place(ev, None, 20.0, 8.0, [], SND, cfg, None)
    assert {p.sound: p.level_db for p in old}["pop"] == cfg["levels_db"]["pop"]


def test_a_sound_on_a_word_moves_into_the_gap_or_steps_back():
    cfg = _cfg()
    words = [(1.70, 2.02), (2.10, 2.60)]
    placed, _ = sfx.place([{"t": 2.0, "kind": "text_pop"}], None, 20.0, None, [(1.7, 2.6)], SND, cfg, words, -10.0)
    p = placed[0]
    assert p.t == 2.04 and p.shift == 0.04 and not p.on_word        # the nearest edge of the gap 2.04-2.08
    far, _ = sfx.place([{"t": 2.3, "kind": "text_pop"}], None, 20.0, None, [(1.7, 2.6)], SND, cfg, words, -10.0)
    q = far[0]
    assert q.t == 2.3 and q.on_word and q.vs_voice_db == -9.0 + cfg["on_word_db"]


def test_the_cta_ding_moves_instead_of_being_dropped():
    cfg = _cfg()
    ev = [{"t": 17.0, "kind": "climax_accent"}, {"t": 17.1, "kind": "cta_button"}]
    placed, info = sfx.place(ev, None, 20.0, None, [], SND, cfg, [(0.0, 0.1)], -10.0)
    ding = next(p for p in placed if p.sound == "ding")
    assert ding.t == round(17.0 + cfg["min_gap_sec"], 3) and ding.shift == round(ding.t - 17.1, 3)
    assert not [s for s in info["skipped"] if s["kind"] == "cta_button"]


def test_density_limit_scales_with_the_length():
    cfg = _cfg()
    ev = [{"t": 0.5 + i * 0.4, "kind": "text_pop"} for i in range(40)]
    _, info = sfx.place(ev, None, 10.0, None, [], SND, cfg, None)
    assert info["limit"] == 6 and info["placed"] == 6                # 12 per 20 s over 10 s


def test_production_kinds_are_mapped_and_impacts_capped():
    cfg = _cfg()
    sf = {k: snd for snd, ks in cfg["sounds_for"].items() for k in ks}
    assert {sf[k] for k in ("text_pop", "callout")} == {"pop"} and sf["action_punch"] == "impact"
    assert sf["punch_in"] == sf["cold_open"] == "whoosh"
    ev = [{"t": 1.0 + 2.0 * i, "kind": "action_punch"} for i in range(4)]
    placed, info = sfx.place(ev, None, 20.0, None, [], SND, cfg, None, voice_peak_db=-16.0)
    assert sum(p.sound == "impact" for p in placed) == 2
    assert any("at most 2 impact" in s["reason"] for s in info["skipped"])
    placed, _ = sfx.place(ev, None, 20.0, None, [], SND, cfg, None)   # RQ2: no voiceover, no cap
    assert sum(p.sound == "impact" for p in placed) == 4


def test_music_levels_with_a_voiceover(monkeypatch):
    from app.p4_planning.audio import service as svc

    plan = SimpleNamespace(plan_meta={"audio": {"voiceover": {"generated": True}}})
    mr = svc.music_role(plan)
    voiced = load_settings("audio").get("music_roles_voiced")["bed"]
    assert mr["voiced"] and mr["bed_lufs"] == voiced["bed_lufs"] and mr["music_depth_db"] == voiced["music_depth_db"]
    vo = load_settings("audio").get("voiceover")["lufs"]
    assert 6 <= vo - mr["bed_lufs"] <= 8 and 14 <= vo - (mr["bed_lufs"] + mr["music_depth_db"]) <= 16
    off = svc.music_role(SimpleNamespace(plan_meta={}))
    assert "voiced" not in off and off["bed_lufs"] == load_settings("audio").get("music_roles")["bed"]["bed_lufs"]


def test_the_impact_cap_keeps_the_climax_and_end_card_hits():
    """PQ-6: with a voiceover, impact is capped at 2. Two earlier action punches (6.867, 7.7 s) once used the cap
    in time order, so the climax accent (9.867 s) and the end-card hit (12.6 s) were skipped.
    Within a sound the kinds rank by kind_priority before time: the climax and end-card hits are kept, the
    punches skipped; without a voiceover (no cap) every impact is placed as before (RQ2)."""
    cfg = _cfg()
    assert cfg["kind_priority"][:3] == ["climax_accent", "climax_start", "end_card"]
    ev = [{"t": 6.867, "kind": "action_punch"}, {"t": 7.7, "kind": "action_punch"},
          {"t": 9.867, "kind": "climax_accent"}]
    placed, info = sfx.place(ev, 12.6, 15.0, 9.867, [], SND, cfg, [(0.0, 0.1)], voice_peak_db=-16.0)
    imp = sorted((p.kind, p.t) for p in placed if p.sound == "impact")
    assert imp == [("climax_accent", 9.867), ("end_card", 12.6)], imp
    assert sorted({s["t"] for s in info["skipped"] if s["reason"] == "at most 2 impact"}) == [6.867, 7.7]
    old, _ = sfx.place(ev, 12.6, 15.0, 9.867, [], SND, cfg, None)
    assert sum(p.sound == "impact" for p in old) == 4
    # the climax keeps the first (strongest) impact variant, as before
    two = {**SND, "impact": [{"peak_sec": 0.05, "duration": 0.5, "id": "best"},
                             {"peak_sec": 0.05, "duration": 0.5, "id": "next"}]}
    placed, _ = sfx.place(ev, 12.6, 15.0, 9.867, [], two, cfg, [(0.0, 0.1)], voice_peak_db=-16.0)
    assert {p.kind: p.variant for p in placed if p.sound == "impact"} == {"climax_accent": "best", "end_card": "next"}


def test_a_capped_readmit_takes_the_fallback_sound():
    """N-7: the impact cap of 2 keeps the climax and end-card
    hits, so the action punch at 4.8 s was skipped and its gap-fill readmit was blocked by the same cap, leaving
    2.57-2.88 s without a sound. A readmit over its sound's cap now takes gap_fill.capped_fallback (impact -> hit,
    5 dB under the voice peak): same moment, the density cap of 12 kept. Without a voiceover nothing changes (RQ2).
    Golden on a real render's timeline events."""
    cfg = _cfg()
    assert cfg["gap_fill"]["capped_fallback"] == {"impact": "hit"}
    ev = [{"kind": k, "t": t} for k, t in (
        ("cold_open", 0.0), ("punch_in", 0.5), ("motion_peak", 2.133), ("cut", 2.675), ("text_pop", 2.835),
        ("action_punch", 4.8), ("cut", 5.4), ("text_pop", 5.715), ("punch_in", 6.9), ("motion_peak", 7.533),
        ("cut", 8.4), ("text_pop", 8.543), ("motion_peak", 8.933), ("cut", 10.8), ("motion_peak", 11.533),
        ("cut", 12.471), ("text_pop", 12.89), ("climax_accent", 13.8), ("punch_in", 13.8), ("cut", 14.4),
        ("freeze", 14.9), ("motion_peak", 14.933), ("text_pop", 15.002), ("cut", 16.9), ("cta_button", 17.88))]
    old = {**cfg, "gap_fill": {k: v for k, v in cfg["gap_fill"].items() if k != "capped_fallback"}}
    args = (ev, 17.6, 20.0, 12.471, [], SND)
    placed, info = sfx.place(*args, cfg, [(0.0, 0.1)], voice_peak_db=-16.0)
    hit = [p for p in placed if p.kind == "readmit"]
    assert [(p.sound, p.t, p.vs_voice_db) for p in hit] == [("hit", 4.8, -5.0)]
    assert {"kind": "readmit", "sound": "hit", "t": 4.8} in info["gap_fill"]["added"]
    assert info["gap_fill"]["longest_gap_sec"] <= cfg["gap_fill"]["max_gap_sec"]
    assert len(placed) == info["limit"] == 12 and info["n7"]["sfx_min_vs_voice_db"] >= -16.0
    assert sorted(p.kind for p in placed if p.sound == "impact") == ["climax_accent", "end_card"]
    assert not [s for s in info["skipped"] if s["kind"] == "readmit"]
    # previously the readmit was dropped by the cap and the gap stayed over the limit
    _, before = sfx.place(*args, old, [(0.0, 0.1)], voice_peak_db=-16.0)
    assert {"kind": "readmit", "sound": "impact", "t": 4.8, "reason": "at most 2 impact"} in before["skipped"]
    assert before["gap_fill"]["longest_gap_sec"] > cfg["gap_fill"]["max_gap_sec"]
    # no voiceover: no cap, no swap (RQ2)
    a, _ = sfx.place(*args, cfg, None)
    b, _ = sfx.place(*args, old, None)
    assert a == b and not any(p.sound == "hit" for p in a)
