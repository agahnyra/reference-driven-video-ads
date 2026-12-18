"""The SFX density cap stays inside the N-7 QA maximum on the actual video length. Rounding to nearest would
give 12 sounds for 19.77 s, which is 12.14 per 20 s against a limit of 12."""
from app.core.rules import load_settings
from app.p4_planning.audio import sfx

SOUNDS = {"whoosh": {"peak_sec": 0.42, "duration": 0.7}, "impact": {"peak_sec": 0.002, "duration": 1.4},
          "riser": {"peak_sec": 1.56, "duration": 1.6}, "hit": {"peak_sec": 0.002, "duration": 0.45},
          "ding": {"peak_sec": 0.002, "duration": 0.9}, "pop": {"peak_sec": 0.001, "duration": 0.11}}


def test_the_cap_rounds_down_on_the_actual_length():
    assert sfx.density_cap(12, 19.77) == 11      # round() would give 12
    assert sfx.density_cap(12, 20.0) == 12 and sfx.density_cap(12, 15.0) == 9
    assert sfx.density_cap(12, 14.97) == 8 and sfx.density_cap(9, 1.0) == 1
    for total in (14.9, 15.0, 19.73, 19.77, 20.0, 20.4):
        assert sfx.density_cap(12, total) * 20.0 / total <= 12 + 1e-9


def test_placed_sounds_stay_within_the_n7_qa_max_on_a_short_video():
    cfg = load_settings("audio").get("sfx_layer")
    qa_max = load_settings("qa").get("naturalness")["n7"]["per_20s"][1]
    many = [{"t": 0.3 + 0.6 * k, "kind": "text_pop"} for k in range(30)]
    placed, info = sfx.place(many, None, 19.77, None, [], SOUNDS, cfg)
    assert info["limit"] == 11 and len(placed) * 20.0 / 19.77 <= qa_max
