"""Portrait and low-resolution footage: framing, upscale, stabiliser border, white balance, close-ups, wordmark."""
import math

import numpy as np
import pytest

from app.core.rules import load_settings
from app.p5_render import qa
from app.p5_render import service as svc
from app.p5_render.framing import consistent_rect, source_fills
from app.p5_render.grade import closed_loop_gains
from app.p5_render.layout import wordmark_sprite
from app.p5_render.restore import upscale_plan
from tests.test_qa import report, three_slots

ET = load_settings("edit_tools")
QA = load_settings("qa")
FCFG = ET.get("framing")
SF = FCFG["consistent"]["source_fills"]
RCFG = load_settings("style").get("reframe")


# ------------------------------------------------------------------ a portrait source fills a portrait canvas
def test_portrait_source_fills_the_canvas():
    assert source_fills([(576, 1024)] * 3, (1080, 1920), [9, 16], SF, 2.2)  # 576p portrait: x1.875
    assert source_fills([(576, 1024), (3840, 2160)], (1080, 1920), [9, 16], SF, 2.2) is None  # one landscape
    assert source_fills([(270, 480)], (1080, 1920), [9, 16], SF, 2.2) is None  # x4: too far enlarged
    assert source_fills([(576, 1024)], (1080, 1920), [9, 16], {**SF, "enabled": False}, 2.2) is None


def test_consistent_rect_does_not_fall_back_to_a_band_on_portrait_footage():
    # content low in the frame, under the bottom cover: no rect keeps force_min_visible on this slot, so without
    # source_fills the cascade falls back to the widest candidate (16:9, a 608 px band)
    e = np.zeros((32, 18))
    e[26:, :] = 1.0
    maps, srcs = [e, np.ones((32, 18))], [(576, 1024), (576, 1024)]
    a, top, trace = consistent_rect(maps, srcs, [None, None], [0.5, 0.5], (1080, 1920), "9:16", FCFG, RCFG)
    assert a == [9, 16] and top == 0 and trace["source_fills"] and trace["foreground_px"] == [0, 1920]
    off = {**FCFG, "consistent": {**FCFG["consistent"], "source_fills": {**SF, "enabled": False}}}
    a2, _, t2 = consistent_rect(maps, srcs, [None, None], [0.5, 0.5], (1080, 1920), "9:16", off, RCFG)
    assert a2 != [9, 16] and not t2.get("source_fills")  # without the rule: a band (16:9)


def test_band_wordmark_is_left_out_below_a_readable_size():
    wm = ET.get("layout")["designs"]["brand_card"]["wordmark"]
    brand = {"primary_color": "#F5C518", "secondary_color": "#111111"}
    name = "Vexora 360° Araç İçi Telefon Tutucu"
    assert wordmark_sprite(name, wm, brand, 432, 60, 1080) is None  # fits only far below 32 px
    assert wordmark_sprite(name, wm, brand, 432, 60) is not None  # without the readable-size check it is drawn
    assert wordmark_sprite("Vexora", wm, brand, 432, 60, 1080) is not None


# ------------------------------------------------------------------ 576p footage: one enlargement, stronger CAS
def test_upscale_sharpening_for_576p():
    up = upscale_plan(576, 1080, ET.get("recovery")["upscale"])
    assert up["upscale"] == 1.875 and up["cas"] == pytest.approx(0.706, abs=1e-3)


# ------------------------------------------------------------------ the stabiliser border, measured exactly
def _rec():
    return {"stabilise": {"smoothing": 30, "zoom_pct": 2.6, "maxshift_px": 5, "maxangle_rad": 0.005}, "why": []}


def test_border_guard_lowers_smoothing_then_drops_stabilisation(monkeypatch, tmp_path):
    scfg, qcfg = ET.get("recovery")["stabilise"], QA.get("pq16_stabilised")
    seen = []

    def fake(src, trf, p, v_in, v_len, crop, cfg):
        seen.append(p["smoothing"])
        return {30: 0.3, 15: 0.01}.get(p["smoothing"], 0.5)

    monkeypatch.setattr(svc, "stab_border", fake)
    rec = _rec()
    svc.border_guard(rec, tmp_path / "s.mp4", tmp_path / "a.trf", 1.0, 2.0, (0, 0, 576, 1024), scfg, qcfg)
    st = rec["stabilise"]
    assert seen == [30, 15] and st["smoothing"] == 15 and st.get("applied", True) and st["trf"] == "a.trf"
    assert st["border_check"]["tried"][0] == {"smoothing": 30, "border_share": 0.3}
    monkeypatch.setattr(svc, "stab_border", lambda *a: 0.4)
    rec = _rec()
    svc.border_guard(rec, tmp_path / "s.mp4", tmp_path / "a.trf", 1.0, 2.0, (0, 0, 576, 1024), scfg, qcfg)
    assert rec["stabilise"]["applied"] is False and "unstabilised" in rec["why"][-1]


def test_pq16_judges_on_the_exact_border_when_measured():
    cfg = QA.get("pq16_stabilised")
    sl = three_slots()
    for s in sl:
        s["render"]["recovery"] = {"stabilise": {"zoom_pct": 2.0}}
    rep = report(sl)
    dark = {0: [0.35], 1: [0.0], 2: [0.31]}  # a dark picture edge read as a border
    assert qa.pq16_stabilised(rep, dark, cfg)["pass"] is False
    res = qa.pq16_stabilised(rep, dark, cfg, {0: 0.0, 1: 0.0, 2: 0.0})
    assert res["pass"] is True and res["judged_on"][0] == "exact" and res["border_excess"][0] == 0.35
    assert qa.pq16_stabilised(rep, dark, cfg, {0: 0.0, 1: 0.1, 2: None})["failed_slots"] == [1, 2]


# ------------------------------------------------------------------ white balance closed at the cuts
def test_closed_loop_gains_close_the_jumps_at_the_cuts():
    cfg = {**ET.get("wb_match")["closed_loop"], "max_gain_dev": ET.get("wb_match")["max_gain_dev"]}
    edges = [[(0.0, 0.0), (0.0, 0.0)], [(-0.12, -0.05), (-0.12, -0.05)], [(0.0, 0.0), (0.0, 0.0)]]
    out = closed_loop_gains(edges, [None, None, None], cfg)

    def jump(i):  # cast change at cut i after the offsets (log gains)
        a = [math.log(out[k]["gains"][0] / out[k]["gains"][1]) if out[k] else 0.0 for k in (i, i + 1)]
        return abs(edges[i][1][0] + a[0] - edges[i + 1][0][0] - a[1]) * 100
    assert jump(0) < 3 and jump(1) < 3  # 12 before the gains
    for w in out:
        if w:
            r = w["gains"][0] / w["gains"][1]
            assert 1 - cfg["max_gain_dev"] - 1e-6 <= r <= 1 + cfg["max_gain_dev"] + 1e-6
            assert w["closed_loop"][0]["edges"]
    kept = closed_loop_gains(edges, [None, None, None], cfg, skip=[False, True, True])
    assert kept == [None, None, None]  # deliberate lighting changes keep their jump


# ------------------------------------------------------------------ PQ-12 on a low-resolution source
def test_pq12_na_when_no_slot_can_reach_the_pixel_floor():
    cfg = QA.get("pq12_shot_variety")
    sl = three_slots()
    for s in sl:
        s["render"]["crop_px"] = [0, 0, 576, 1024]
    res = qa.pq12_shot_variety(report(sl, layout={"picture_px": [0, 1920]}), cfg, (1080, 1920))
    assert res["pass"] is None and res["why"] == "source resolution below close-up floor"
    assert res["max_zoom_by_pixels"] < cfg["min_zoom"]
    for s in sl:
        s["render"]["crop_px"] = [0, 0, 2160, 3840]  # a 4K crop could: all wide still fails
    assert qa.pq12_shot_variety(report(sl, layout={"picture_px": [0, 1920]}), cfg, (1080, 1920))["pass"] is False


# ------------------------------------------------------------------ the shop's web address keeps its case
def test_web_address_is_not_upper_cased_into_a_badge():
    from app.p5_render.endcard import is_address

    assert is_address("vexora.co") and is_address("www.shop.com.tr/urun") and is_address("https://vexora.co")
    assert not is_address("Steam") and not is_address("PC · Mac") and not is_address("Google Play")
    assert load_settings("end_cards").get("components")["platforms"]["address_case"] == "as_written"
