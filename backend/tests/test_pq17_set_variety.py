"""PQ-17 set variety: render QA judges the rendered ads of a set with the planning limits (selection.json
set_variety, p4_planning/set_variety.py); qa.json holds only the opening-frame method."""
from __future__ import annotations

import numpy as np
import pytest

from app.core.rules import load_settings
from app.p4_planning import set_variety as sv
from app.p5_render.set_qa import (
    Opening,
    SetEntry,
    grid_of,
    opening_pair,
    opening_verdict,
    pq17_parts,
    rendered_ad,
    set_deliverable,
    shown_window,
    voice_of_report,
)


@pytest.fixture(scope="module")
def sc():
    return load_settings("selection").get("set_variety")


def test_qa_holds_only_the_opening_method():
    m = load_settings("qa").get("pq17_set_variety")
    assert set(m) == {"probe_sec", "corr_grid", "dhash_grid"}  # no limit is copied from selection.json
    assert m["probe_sec"] == [0.2, 0.6, 1.0] and m["dhash_grid"] == [9, 8]  # 64-bit hash: 8 rows x 8 differences


def test_the_rendered_window_carries_the_retime_and_stops_at_the_card():
    # a retimed slot: render 18.68-20.501 over output 10.8-12.471
    s = {"render_in": 18.68, "render_out": 20.501, "output_in": 10.8, "output_out": 12.471}
    assert shown_window(s, None) == (18.68, 20.501)
    assert shown_window(s, 12.6) == (18.68, 20.501)  # card after the slot
    assert shown_window(s, 11.8) == (18.68, round(18.68 + 1.0 * (1.821 / 1.671), 3))  # source per output second
    assert shown_window(s, 10.8) is None  # wholly under the card
    assert shown_window({"render_in": 1.0}, None) is None


def test_opening_verdicts_on_the_v9_renders(sc):
    """Golden: openings measured on a real rendered set (mean grid corr, mean 64-bit dHash at 0.2 / 0.6 / 1.0 s,
    footage rows) with set_qa.opening_greys."""
    assert sc["same_open_corr"] == 0.9 and sc["same_open_dhash"] == 12 and sc["alike_open_corr"] == 0.8
    assert opening_verdict(0.906, 13.67, sc) == "same shot"  # two ads open on the same clip
    assert opening_verdict(0.995, 2.33, sc) == "same shot"  # the same clip, nearly identical frames
    assert opening_verdict(0.819, 28.0, sc) == "alike"  # two clips of one dashboard scene
    assert opening_verdict(0.775, 30.33, sc) is None  # different openings
    assert opening_verdict(0.414, 24.67, sc) is None and opening_verdict(0.41, 24.33, sc) is None  # different openings
    assert opening_verdict(0.5, 12, sc) == "same shot"  # the hash alone decides too


def test_grid_and_pair_measure():
    img = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [20, 20, 30, 30], [20, 20, 30, 30]], float)
    assert grid_of(img, 2, 2) == [0.0, 10.0, 20.0, 30.0]
    sc_ = {"same_open_corr": 0.9, "same_open_dhash": 12, "alike_open_corr": 0.8}
    a = Opening(1, [[0.0, 1.0, 2.0, 3.0]], [[0] * 64], [0.2])
    b = Opening(2, [[3.0, 2.0, 1.0, 0.0]], [[1] * 64], [0.2])
    r = opening_pair(a, b, sc_)
    assert r["mean_corr"] == -1.0 and r["mean_dhash"] == 64 and r["verdict"] is None
    assert opening_pair(a, Opening(3, [[0.0, 1.0, 2.0, 3.5]], [[0] * 64], [0.2]), sc_)["verdict"] == "same shot"
    assert opening_pair(a, Opening(4), sc_)["measured"] is False


def _ad(pid, windows, genre="electronic_pop", voice="Eric", hook="Kod yaz", concept=None, lead=None):
    return sv.AdRecord(pid, [sv.Window(*w) for w in windows], concept or f"c{pid}", lead or f"fact {pid}", hook,
                       None, [hook], {"genre": genre, "energy": "driving", "bpm_band": "120-140"}, voice, "standard")


def _entry(cid, ad, src=None, op=None):
    return SetEntry(cid, ad.plan_id if ad else cid, ad, {} if ad else None, src or f"fal:music:{cid}", None,
                    op if op is not None else Opening(ad.plan_id if ad else cid, [[0.0, 1.0, 2.0, 3.0]], [[0] * 64]),
                    [])


def test_a_set_of_distinct_ads_passes_and_a_shared_opening_fails(sc):
    # windows: (media, t0, t1, role, clip, slot, scene)
    a = _ad(1, [(1, 0.0, 2.0, "hook", 10, 0, 1), (2, 0.0, 2.0, "feature", 20, 1, 2)], hook="Kod yaz")
    b = _ad(2, [(3, 0.0, 2.0, "hook", 30, 0, 3), (4, 0.0, 2.0, "feature", 40, 1, 4)], genre="rock_indie",
            hook="Oyunla öğren")
    ops = [Opening(1, [[0.0, 1.0, 2.0, 3.0]], [[0] * 64]), Opening(2, [[3.0, 2.0, 1.0, 0.0]], [[1] * 64])]
    p = pq17_parts([_entry(1, a, op=ops[0]), _entry(2, b, op=ops[1])], [], sc, {}, [], [])
    assert all(p[k]["pass"] for k in ("set_variety", "opening_frames", "music_source", "music_genre")), p
    # the same opening scene (the planning key) and the same rendered opening, the same music file and genre
    c = _ad(3, [(1, 5.0, 7.0, "hook", 11, 0, 1), (5, 0.0, 2.0, "feature", 50, 1, 5)], hook="Tasarla")
    p = pq17_parts([_entry(1, a, "fal:music:x", ops[0]), _entry(3, c, "fal:music:x",
                                                             Opening(3, [[0.0, 1.0, 2.0, 3.1]], [[0] * 64]))],
                   [], sc, {}, [], [])
    assert p["set_variety"]["pass"] is False
    assert [i["part"] for i in p["set_variety"]["issues"]] == ["opening_scene", "music_lane"]  # one lane too
    assert p["set_variety"]["issues"][0]["creatives"] == [1, 3]
    assert p["opening_frames"]["failing"][0]["verdict"] == "same shot"
    assert p["music_source"]["pass"] is False and p["music_genre"]["pass"] is False


def test_a_shared_opening_scene_passes_only_on_distinct_rendered_openings(sc):
    """With opening_scene_exception, set_variety asks the rendered openings of ads that share an opening scene; apart
    windows and distinct rows on every probe pass as
    info, the same rendered shot keeps opening_scene, and a delivered reference (no render here) keeps it too."""
    assert sc["opening_scene_exception"]["enabled"] and sc["levels"]["opening_scene_shared"] == "info"
    a = _ad(1, [(1, 0.0, 2.0, "hook", 10, 0, 1), (2, 0.0, 2.0, "feature", 20, 1, 2)], hook="Kod yaz")
    c = _ad(3, [(1, 5.0, 7.0, "hook", 11, 0, 1), (5, 0.0, 2.0, "feature", 50, 1, 5)], genre="rock_indie",
            hook="Tasarla")
    apart = [Opening(1, [[0.0, 1.0, 2.0, 3.0]] * 3, [[0] * 64] * 3), Opening(3, [[3.0, 2.0, 1.0, 0.0]] * 3,
                                                                           [[1] * 64] * 3)]
    p = pq17_parts([_entry(1, a, op=apart[0]), _entry(3, c, op=apart[1])], [], sc, {}, [], [])
    assert p["set_variety"]["pass"] is True and p["opening_frames"]["pass"] is True
    shared = p["set_variety"]["info"]
    assert [i["part"] for i in shared] == ["opening_scene_shared"] and shared[0]["creatives"] == [1, 3]
    # one probe row alike (corr >= alike_open_corr) is enough to keep the error, as the planning rule says
    rows = Opening(3, [[3.0, 2.0, 1.0, 0.0], [0.0, 1.0, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0]], [[1] * 64] * 3)
    p = pq17_parts([_entry(1, a, op=apart[0]), _entry(3, c, op=rows)], [], sc, {}, [], [])
    assert [i["part"] for i in p["set_variety"]["issues"]] == ["opening_scene"]
    ref = _ad(9, [(1, 5.0, 7.0, "hook", 11, 0, 1)], hook="Eski")
    ref.copy_only = True
    p = pq17_parts([_entry(1, a, op=apart[0])], [ref], sc, {}, [], [])
    assert "opening_scene" in {i["part"] for i in p["set_variety"]["issues"]}


def test_missing_ledger_lane_or_frames_hold_the_set_and_empty_refs_are_no_refs(sc):
    a = _ad(1, [(1, 0.0, 2.0, "hook", 10, 0, 1)])
    p = pq17_parts([_entry(1, a), _entry(2, None)], [], sc, {}, [], [])
    assert p["ledger"]["missing"] and p["set_variety"]["pass"] is None and "opening_frames" not in p
    assert pq17_parts([_entry(1, None), _entry(2, None)], [], sc, {}, [], [])["ledger"]["missing"]  # no ledgers
    b = _ad(2, [(3, 0.0, 2.0, "hook", 30, 0, 3)], genre="rock_indie", hook="Başka")
    b.music_lane = None
    p = pq17_parts([_entry(1, a), _entry(2, b)], [], sc, {}, [], [])
    assert p["music_genre"]["missing"]
    e = _entry(2, _ad(2, [(3, 0.0, 2.0, "hook", 30, 0, 3)], genre="rock_indie", hook="Başka"))
    e.opening = None
    assert pq17_parts([_entry(1, a), e], [], sc, {}, [], [])["opening_frames"]["missing"]


def test_a_delivered_reference_counts_for_the_opening_only(sc):
    a = _ad(1, [(1, 0.0, 2.0, "hook", 10, 0, 1), (2, 0.0, 2.0, "feature", 20, 1, 2)])
    ref = _ad(9, [(1, 0.5, 2.5, "hook", 10, 0, 1), (2, 0.0, 2.0, "feature", 20, 1, 2)], hook="Eski")
    ref.copy_only = True
    p = pq17_parts([_entry(1, a)], [ref], sc, {}, [], [])
    parts = {i["part"] for i in p["set_variety"]["issues"]}
    assert "opening_scene" in parts and "shared_windows" not in parts and "clip_share" not in parts
    assert p["set_variety"]["refs"] == [9]


def test_same_genre_fails_same_energy_and_tempo_only_warns(sc):
    a = _ad(1, [(1, 0.0, 2.0, "hook", 10, 0, 1)], genre="electronic_pop")
    b = _ad(2, [(3, 0.0, 2.0, "hook", 30, 0, 3)], genre="rock_indie", hook="Başka")
    ops = [Opening(1, [[0.0, 1.0, 2.0, 3.0]], [[0] * 64]), Opening(2, [[3.0, 2.0, 1.0, 0.0]], [[1] * 64])]
    p = pq17_parts([_entry(1, a, op=ops[0]), _entry(2, b, op=ops[1])], [], sc, {}, [], [])
    assert p["music_genre"]["pass"] is True and p["music_genre"]["warnings"][0]["energy"] == "driving"
    a.music_lane, b.music_lane = ({**x.music_lane, "bpm_band": None} for x in (a, b))  # audio: tempo outside every band
    p = pq17_parts([_entry(1, a, op=ops[0]), _entry(2, b, op=ops[1])], [], sc, {}, [], [])
    assert p["music_genre"]["pass"] is True and p["music_genre"]["warnings"] == []


def test_set_deliverable():
    rel = {1: {"deliverable": True}, 2: {"deliverable": True}}
    assert set_deliverable(rel, {"pass": True}, {"pass": True}) == {"deliverable": True, "blocking": []}
    assert set_deliverable(rel, {"pass": True}, {"pass": None, "why": "no set"})["deliverable"] is True
    assert set_deliverable(rel, {"pass": True}, {"pass": None, "missing": True})["blocking"] == ["PQ-17"]
    assert set_deliverable({**rel, 2: {"deliverable": False}}, {"pass": True}, {"pass": False})["blocking"] == [
        "c2", "PQ-17"]


def test_the_rendered_ad_reads_the_report_and_the_ledger():
    rep = {"slots": [{"clip_id": 514, "media_id": 26, "role": "hook", "render_in": 1.5, "render_out": 4.175,
                      "output_in": 0.0, "output_out": 2.675, "on_screen_text": "Kodu oyunla öğren"},
                     {"clip_id": 530, "media_id": 31, "role": "closing", "render_in": 0.5, "render_out": 3.6,
                      "output_in": 16.9, "output_out": 20.0}],
           "audio": {"items": [{"kind": "music", "source": "fal:fal-ai/elevenlabs/music:01a"},
                               {"kind": "voiceover", "source": "fal:Eric:elevenlabs/tts/eleven-v4"}]}}
    led = {"concept": "demo:question", "lead_fact": "offer", "windows": [{"clip_id": 514, "scene": 7}],
           "music_lane_used": {"genre": "electronic_pop", "energy": "driving", "bpm_band": "120-140"}}
    ad = rendered_ad(154, rep, led, 18.0, {514: 8, 530: 12}, "Kod yazmak bir oyun.")
    assert [(w.clip_id, w.t0, w.t1, w.scene, w.slot) for w in ad.windows] == [(514, 1.5, 4.175, 7, 0),
                                                                              (530, 0.5, 1.6, 12, 1)]
    assert ad.hook_headline == "Kodu oyunla öğren" and ad.first_sentence == "Kod yazmak bir oyun."
    assert ad.voice == voice_of_report(rep) == "Eric" and ad.concept == "demo:question"
