"""Curated SFX pack: generated through fal under a hard $1.00 cap, measured (crest factor, spectral centroid, onset
sharpness, clicks, DC) and selected per role in code with a recorded reason; the procedural pack stays the fallback."""
import io
import json

import numpy as np
import pytest
from scipy.io import wavfile

from app.core import fal as falmod
from app.core import storage
from app.core.rules import load_settings
from app.p4_planning.audio import sfx
from app.p4_planning.audio import sfx_library as L

SR = L.SR


def _impact(dc=0.0):
    t = np.arange(int(1.2 * SR)) / SR
    x = np.sin(2 * np.pi * 70 * t) * np.exp(-t / 0.25) + 0.6 * np.random.default_rng(1).standard_normal(len(t)) * \
        np.exp(-t / 0.01)
    x = 0.5 * x + dc
    return np.stack([x, x], axis=1)


def _tone(click=False):
    """A decaying 220 Hz tone; with click=True a single-sample digital spike sits in its tail."""
    t = np.arange(int(1.0 * SR)) / SR
    x = 0.5 * np.sin(2 * np.pi * 220 * t) * np.exp(-t / 0.3)
    if click:
        x[30000] += 0.5
    return np.stack([x, x], axis=1)


def _whoosh():
    t = np.arange(int(0.8 * SR)) / SR
    env = np.where(t < 0.5, (t / 0.5) ** 2, np.clip((0.8 - t) / 0.3, 0, 1))
    n = np.random.default_rng(2).standard_normal(len(t))
    hp = np.diff(n, prepend=0)  # brighter noise
    x = 0.3 * hp * env
    return np.stack([x, x], axis=1)


def test_settings_cap_price_and_terms():
    g = load_settings("audio").get("sfx_generation")
    assert g["max_usd"] <= 1.0 and g["usd_per_sec"] > 0 and "Commercial use" in g["terms"]
    planned = sum(it["sec"] * g["usd_per_sec"] for items in g["candidates"].values() for it in items)
    assert planned <= g["max_usd"]
    sel = load_settings("audio").get("sfx_selection")
    assert set(sel["roles"]) == set(sfx.SOUNDS)


def test_measure_tells_an_impact_from_a_whoosh_and_finds_clicks():
    mk = load_settings("audio").get("sfx_selection")["measure"]
    imp = L.measure(_impact(), SR, mk["attack_within_db"], mk["edge_ms"])
    wh = L.measure(_whoosh(), SR, mk["attack_within_db"], mk["edge_ms"])
    assert imp["attack_ms"] <= 20 and imp["crest_db"] > 10 and imp["centroid_hz"] < wh["centroid_hz"]
    assert wh["attack_ms"] >= 200 and 0.4 < wh["peak_share"] < 0.8
    gate = load_settings("audio").get("sfx_selection")["gate"]
    clean = L.measure(_tone(), SR, mk["attack_within_db"], mk["edge_ms"])
    clicked = L.measure(_tone(click=True), SR, mk["attack_within_db"], mk["edge_ms"])
    assert clicked["click_db"] > gate["click_db_max"] >= max(clean["click_db"], imp["click_db"], wh["click_db"])
    assert L.measure(_impact(dc=0.05), SR)["dc_share"] > gate["dc_share_max"]


def test_prepare_removes_dc_and_edge_clicks_and_normalises():
    pack = load_settings("audio").get("sfx_pack")
    gate = load_settings("audio").get("sfx_selection")["gate"]
    y = L.prepare(_impact(dc=0.05), "impact", pack)
    m = L.measure(y, SR, 6.0, 0.02)
    assert m["dc_share"] <= gate["dc_share_max"] and m["edge_start_db"] <= gate["edge_db_max"]
    assert m["edge_end_db"] <= gate["edge_db_max"]
    assert float(np.abs(y).max()) <= 10 ** (pack["normalise"]["peak_dbfs"] / 20) + 1e-6


def _cand(role, **meas):
    base = {"dc_share": 0.0, "edge_start_db": -100.0, "edge_end_db": -100.0, "click_db": 5.0}
    return {"role": role, "measure": {"raw": dict(base), "prepared": {**base, **meas}}}


def test_select_keeps_the_best_per_role_and_never_a_clicking_one():
    rules = {"gate": {"dc_share_max": 0.01, "edge_db_max": -60.0, "click_db_max": 20.0},
             "roles": {"impact": {"keep": 2, "min_met": 2, "ranges": {"attack_ms": [0, 20], "crest_db": [10, 30]}}}}
    cands = {"a": _cand("impact", attack_ms=5, crest_db=20), "b": _cand("impact", attack_ms=15, crest_db=12),
             "c": _cand("impact", attack_ms=2, crest_db=20, click_db=33.0),  # best numbers, but it clicks
             "d": _cand("impact", attack_ms=200, crest_db=20)}               # 1 of 2: below min_met
    sel = L.select(cands, rules)["impact"]
    assert [s["id"] for s in sel] == ["a", "b"] and sel[0]["criteria_met"] == 2
    assert "attack_ms 5 in [0, 20]" in sel[0]["reason"]


def _wav_bytes(x):
    buf = io.BytesIO()
    wavfile.write(buf, SR, x.astype(np.float32))
    return buf.getvalue()


def test_generate_stops_at_the_cap_and_records_terms(monkeypatch):
    g = dict(load_settings("audio").get("sfx_generation"))
    g["max_usd"] = 0.0045  # two 1-second whooshes at $0.002; no 0.5 s G4 click ($0.001) fits after them
    monkeypatch.setattr(L, "_cfg", lambda: g)
    ff = falmod.FakeFal({g["endpoint"]: {"audio": {"url": "https://fal.invalid/s.wav", "content_type": "audio/wav",
                                                   "file_name": "s.wav"}}},
                        files={g["endpoint"]: _wav_bytes(_whoosh())})
    falmod.set_fal_override(ff)
    try:
        out = L.generate()
    finally:
        falmod.set_fal_override(None)
    assert len(out["generated"]) == 2 and out["spent_usd"] == pytest.approx(0.004) and out["skipped"]
    assert len(ff.calls) == 2 and ff.calls[0]["arguments"]["duration_seconds"] == 1.0
    m = L.load_manifest()
    c = next(iter(m["candidates"].values()))
    assert c["license"] == "generated" and c["terms"] == g["terms"] and c["request_id"].startswith("fake-")
    assert L.generate()["generated"] == []  # cached, nothing paid twice


def test_curated_variants_rotate_and_procedural_is_the_fallback(db):
    pack = load_settings("audio").get("sfx_pack")
    m = L.load_manifest()
    for i in range(2):
        rel = f"{L.DIR}/prepared/w{i}.wav"
        p = storage.abspath(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(str(p), SR, L.prepare(_whoosh(), "whoosh", pack).astype(np.float32))
        m["candidates"][f"w{i}"] = {"role": "whoosh", "prepared": rel, "peak_sec": 0.5, "duration": 0.8,
                                    "request_id": f"r{i}", "endpoint": "fal-ai/x", "terms": "t"}
    m["selection"] = {"roles": {"whoosh": [{"id": "w0"}, {"id": "w1"}]}}
    L.save_manifest(m)
    snd = sfx.resolve_sounds(db)
    assert [v["origin"] for v in snd["whoosh"]] == ["curated", "curated"]
    assert snd["impact"][0]["origin"] == "procedural"
    assert snd["whoosh"][0]["audio_file"].license == "generated"
    assert snd["whoosh"][0]["audio_file"].source == "fal:fal-ai/x:r0"
    cfg = load_settings("audio").get("sfx_layer")
    ev = [{"t": 2.0, "kind": "whip"}, {"t": 5.0, "kind": "whip"}, {"t": 8.0, "kind": "zoom"}]
    placed, _ = sfx.place(ev, None, 12.0, None, [], snd, {**cfg, "climax_fallback": False})
    assert [p.variant for p in placed] == ["w0", "w1", "w0"]
    assert placed[0].start == pytest.approx(1.5)
    assert sfx.resolve_sounds(db, "procedural")["whoosh"][0]["origin"] == "procedural"
    json.dumps([p.as_dict() for p in placed])


def test_game_sounds_stay_out_of_a_purchase_ad(db):
    """The curated hits were generated as a game UI click and a coin ding. For a purchase or visit project (e.g. a car
    phone holder) they are left out and the hit falls back to the procedural sound."""
    cfg = load_settings("audio").get("sfx_layer")
    assert cfg["exclude_prompt_terms"]["purchase"] == ["game", "coin"] and "install" not in cfg["exclude_prompt_terms"]
    pack = load_settings("audio").get("sfx_pack")
    m = L.load_manifest()
    for i, prompt in enumerate(["mobile game UI button click, satisfying pop", "game coin collect ding",
                                "soft crisp digital tap, interface button sound"]):
        rel = f"{L.DIR}/prepared/h{i}.wav"
        p = storage.abspath(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(str(p), SR, L.prepare(_whoosh(), "hit", pack).astype(np.float32))
        m["candidates"][f"h{i}"] = {"role": "hit", "prompt": prompt, "prepared": rel, "peak_sec": 0.01,
                                    "duration": 0.3, "request_id": f"q{i}", "endpoint": "fal-ai/x", "terms": "t"}
    m["selection"] = {"roles": {"hit": [{"id": "h0"}, {"id": "h1"}]}}
    L.save_manifest(m)
    assert [v["id"] for v in L.curated_sounds()["hit"]] == ["h0", "h1"]
    assert L.curated_sounds(["game", "coin"]) is None
    assert sfx.resolve_sounds(db, "curated", ["game", "coin"])["hit"][0]["origin"] == "procedural"
    m["selection"] = {"roles": {"hit": [{"id": "h0"}, {"id": "h2"}]}}
    L.save_manifest(m)
    assert [v["id"] for v in sfx.resolve_sounds(db, "curated", ["game"])["hit"]] == ["h2"]  # "gamer" would stay
