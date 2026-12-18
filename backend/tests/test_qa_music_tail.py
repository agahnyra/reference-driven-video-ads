"""QA PQ-11 music_tail: a music bed that runs out before the end card."""
import numpy as np

from app.core.rules import load_settings
from app.p5_render.qa import duck_db, music_tail

CFG = load_settings("qa").get("pq11_music_tail")
HOLD = float(load_settings("audio").get("music_ending")["hold_sec"])
F = CFG["frame_sec"]
T = np.arange(0, 20.0, F) + F / 2


def bed(level_db, tail_from=None, tail_db=None):
    db = np.full_like(T, level_db)
    if tail_from is not None:
        db[T >= tail_from] = tail_db
    return 10 ** (db / 10)


def test_steady_bed_passes_and_the_fade_after_hold_is_not_measured():
    p = bed(-18.0, tail_from=18.4 + HOLD + 0.05, tail_db=-80.0)  # the designed end fade after hold_sec
    r = music_tail(p, F, 0.0, 18.4, 17.65, HOLD, None, CFG)
    assert r["pass"] is True and "warning" not in r and abs(r["drop_db"]) < 0.5


def test_a_bed_that_runs_out_fails_and_a_partial_drop_warns():
    gone = music_tail(bed(-18.0, 16.9, -54.0), F, 0.0, 18.4, 17.65, HOLD, None, CFG)  # runs out early
    assert gone["pass"] is False and gone["drop_db"] > CFG["fail_db"]
    soft = music_tail(bed(-18.0, 17.0, -27.0), F, 0.0, 18.4, 17.65, HOLD, None, CFG)
    assert soft["pass"] is True and "warning" in soft and CFG["warn_db"] < soft["drop_db"] <= CFG["fail_db"]


def test_voice_ducking_is_undone_before_comparing():
    duck = {"intervals": [[17.65, 19.04]], "depth_db": -12.0, "attack_sec": 0.05, "release_sec": 0.2}
    p = 10 ** ((-18.0 + duck_db(T, duck["intervals"], -12.0, 0.05, 0.2)) / 10)  # ducked under the CTA line only
    assert music_tail(p, F, 0.0, 18.4, 17.65, HOLD, None, CFG)["drop_db"] > 6  # as mixed it would look like a drop
    r = music_tail(p, F, 0.0, 18.4, 17.65, HOLD, duck, CFG)
    assert r["pass"] is True and "warning" not in r and r["undocked"]


def test_settings_are_sourced():
    assert 0 < CFG["warn_db"] < CFG["fail_db"] and CFG["before_card_sec"] > 0
