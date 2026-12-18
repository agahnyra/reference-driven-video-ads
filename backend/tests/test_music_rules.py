"""Music pure rules: sections and BPM target for generated music, music-description checks and
provider arguments, analysis measurements and the agree-or-code combination, music edit (in-point, loops, fades),
ducking envelope, voiceover slot fit, provider timestamps and script-word alignment."""
import numpy as np
import pytest

from app.core.rules import load_settings
from app.p4_planning.audio import beats
from app.p4_planning.audio import music_analysis as ma
from app.p4_planning.audio import music_edit as me
from app.p4_planning.audio import music_prompt as mp
from app.p4_planning.audio.subtitles import Word
from app.p4_planning.audio.tts import align_words, parse_timestamps

ROLES = ["hook", "establishing", "feature", "usage", "climax", "closing"]
LENGTHS = [1.788, 2.262, 2.823, 3.042, 2.554, 2.531]  # a real 15.0 s plan


def g():
    return load_settings("audio").get("music_generation")


# ----------------------------------------------------------------------------- generation targets
def test_sections_follow_roles_and_merge_short_ones():
    secs = mp.sections_from_timeline(ROLES, LENGTHS, g()["section_of_role"], 3.0, tail_sec=3.0)
    # short intro (hook 1.79 s) and peak (climax 2.55 s) grow into the next section; the peak keeps its start
    assert [s.name for s in secs] == ["intro", "build", "peak", "outro"]
    assert secs[0].end == pytest.approx(3.0, abs=1e-3) and secs[1].start == secs[0].end
    assert secs[2].start == pytest.approx(9.915, abs=1e-3) and secs[2].roles == ["climax"]
    assert secs[2].end == pytest.approx(12.915, abs=1e-3)
    assert secs[-1].end == pytest.approx(18.0, abs=1e-3)
    assert all(s.length >= 3.0 for s in secs)


def test_sections_keep_peak_name_when_merging():
    secs = mp.sections_from_timeline(["hook", "climax", "closing"], [4.0, 1.0, 4.0],
                                     g()["section_of_role"], 3.0)
    assert "peak" in [s.name for s in secs]


def test_target_bpm_profile_then_cut_grid_then_clamp():
    assert mp.target_bpm(LENGTHS, (80, 140), [2, 4, 8], 110, profile_bpm=124) == (124.0, "profile")
    bpm, how = mp.target_bpm(LENGTHS, (80, 140), [2, 4, 8], 110)
    med = sorted(LENGTHS)[len(LENGTHS) // 2 - 1: len(LENGTHS) // 2 + 1]
    assert how == "cut_grid" and bpm == pytest.approx(60 * 4 / (sum(med) / 2), abs=0.1)  # 4 beats per median cut
    assert mp.target_bpm([0.5, 0.5], (80, 140), [2], 110) == (140.0, "clamped")


# ----------------------------------------------------------------------------- music description
def _answer(names):
    return {"summary": "Bright adventure theme.", "global_styles": ["orchestral adventure", "warm strings"],
            "negative_styles": ["harsh distortion"],
            "sections": [{"name": n, "styles": ["rising percussion"]} for n in names]}


def test_validate_prompt_rules():
    secs = mp.sections_from_timeline(ROLES, LENGTHS, g()["section_of_role"], 3.0)
    names = [s.name for s in secs]
    assert mp.validate_prompt(_answer(names), secs, g()) == []
    bad = _answer(list(reversed(names)))
    bad["global_styles"].append("epic choir vocals")
    bad["sections"][0]["styles"].append("128 bpm drive")
    bad["sections"][1]["styles"].append("a very long style tag here")
    errs = mp.validate_prompt(bad, secs, g())
    assert any("exactly" in e for e in errs)
    assert any("instrumental" in e for e in errs)
    assert any("tempo" in e for e in errs)
    assert any("more than 4 words" in e for e in errs)


def test_generation_args_per_model_family():
    secs = mp.sections_from_timeline(ROLES, LENGTHS, g()["section_of_role"], 3.0, tail_sec=3.0)
    ans = _answer([s.name for s in secs])
    el = mp.generation_args("fal-ai/elevenlabs/music", ans, secs, 88.9, 18.0)
    plan = el["composition_plan"]
    assert sum(s["duration_ms"] for s in plan["sections"]) == 18000
    assert "instrumental" in plan["positive_global_styles"] and "89 bpm" in plan["positive_global_styles"]
    assert "vocals" in plan["negative_global_styles"]
    ca = mp.generation_args("cassetteai/music-generator", ans, secs, 88.9, 18.0)
    assert ca["duration"] == 18 and "Instrumental, 89 BPM" in ca["prompt"] and "No " in ca["prompt"]
    sa = mp.generation_args("fal-ai/stable-audio-25/text-to-audio", ans, secs, 88.9, 18.0, seed=7)
    assert sa["seconds_total"] == 18 and sa["seed"] == 7
    ly = mp.generation_args("fal-ai/lyria2", ans, secs, 88.9, 18.0)
    assert "vocals" in ly["negative_prompt"]


def test_a_voiced_plan_asks_for_a_continuous_bed():
    """N-6: under a voiceover code adds a continuous bed and
    rules out stop-time and breaks, whatever the model wrote; voiceover off: the arguments are unchanged (RQ2)."""
    vs = g()["voiced_styles_always"]
    secs = mp.sections_from_timeline(ROLES, LENGTHS, g()["section_of_role"], 3.0, tail_sec=3.0)
    ans = _answer([s.name for s in secs])
    off = mp.generation_args("fal-ai/elevenlabs/music", ans, secs, 88.9, 18.0)
    assert off == mp.generation_args("fal-ai/elevenlabs/music", ans, secs, 88.9, 18.0, voiced=False)
    on = mp.generation_args("fal-ai/elevenlabs/music", ans, secs, 88.9, 18.0, voiced=True)["composition_plan"]
    assert set(vs["positive"]) <= set(on["positive_global_styles"]) and "stop-time" in on["negative_global_styles"]
    assert set(vs["negative"]) <= set(on["negative_global_styles"])
    assert not set(vs["positive"]) & set(off["composition_plan"]["positive_global_styles"])
    assert not set(vs["negative"]) & set(off["composition_plan"]["negative_global_styles"])
    ca = mp.generation_args("cassetteai/music-generator", ans, secs, 88.9, 18.0, voiced=True)
    assert vs["positive"][0] in ca["prompt"] and "no stop-time" in ca["prompt"]
    assert "stop-time" in mp.generation_args("fal-ai/lyria2", ans, secs, 88.9, 18.0, voiced=True)["negative_prompt"]
    assert all(len(x.split()) <= g()["max_style_words"] for x in vs["positive"] + vs["negative"])


# ----------------------------------------------------------------------------- analysis (pure parts)
def test_downbeats_pick_the_strongest_bar_phase():
    bts = [i * 0.5 for i in range(16)]
    strength = [1.0 if i % 4 == 1 else 0.2 for i in range(16)]
    assert ma.downbeats_from_beats(bts, strength, 4) == [0.5, 2.5, 4.5, 6.5]


def test_energy_sections_shape_intro_ending():
    rms = np.array([0.1] * 40 + [0.5] * 40 + [1.0] * 40 + [0.05] * 4)
    e = ma.energy_windows(rms, 0.05, 0.5)
    assert max(e) == 1.0 and len(e) == 13
    secs = ma.section_stats([0.0, 2.0, 4.0, 6.2], e, 0.5)
    assert ma.peak_candidates(secs, 2)[0] == 2 and secs[2]["level"] == "high" and secs[0]["level"] == "low"
    assert ma.energy_shape([0.1, 0.1, 0.5, 0.5, 1.0, 1.0]) == "rising"
    assert ma.energy_shape([0.2, 0.9, 0.2]) == "arc"
    assert ma.intro_level([0.1] * 4 + [1.0] * 8, 0.5, 0.35) == "quiet"
    assert ma.ending_type([1.0, 0.8, 0.5, 0.3, 0.1, 0.05], 0.5) == "fade_out"


def _m(peaks=(2, 1)):
    return ma.Measurements(12.0, 120.0, [], [], [], 0.5,
                           [{"index": i, "start": i * 4.0, "end": i * 4.0 + 4.0, "energy": e}
                            for i, e in enumerate([0.2, 0.6, 0.9])], list(peaks),
                           {"energy_shape": "rising", "intro": "quiet", "ending": "hard_stop", "peak_section": 2})


def test_combine_agree_or_code():
    m = _m()
    agree = {"mood": "epic", "energy_shape": "arc", "has_vocals": "no", "intro": "quiet", "ending": "fade_out",
             "peak_section": "1"}
    final, info = ma.combine({"gemini": agree, "glm": dict(agree)}, m)
    assert final["peak_section"] == 1 and final["energy_shape"] == "arc" and final["mood"] == "epic"
    assert info["disagreements"] == 0
    other = {**agree, "energy_shape": "wave", "peak_section": "0", "mood": "calm", "has_vocals": "yes"}
    final, info = ma.combine({"gemini": agree, "glm": other}, m)
    assert final["energy_shape"] == "rising"            # disagreement → code measurement
    assert final["peak_section"] == 2                   # disagreement → code's peak
    assert final["mood"] == "mixed" and final["has_vocals"] == "yes"   # conservative: assume vocals
    # agreement on a section the measurement does not support → code
    off = {**agree, "peak_section": "0"}
    final, _ = ma.combine({"gemini": off, "glm": dict(off)}, m)
    assert final["peak_section"] == 2
    # code only; generated with forced instrumental
    final, info = ma.combine({}, m, instrumental_known=True)
    assert final["has_vocals"] == "no" and info["questions"]["intro"]["how"] == "code_only"


# ----------------------------------------------------------------------------- music edit
CFG = {"fade_in_sec": 0.4, "anti_click_sec": 0.02, "loop_crossfade_sec": 0.25, "max_peak_shift_sec": 0.6}


def test_peak_lands_on_climax_snapped_to_downbeat():
    downs = [i * 2.0 for i in range(30)]  # 120 BPM, 4/4
    ed = me.plan_edit(60.0, downs, 15.0, peak_start=32.1, climax_start=9.915, intro_quiet=False, cfg=CFG,
                      fade_out=1.0)
    assert ed.in_point == 22.0                       # 32.1 − 9.915 = 22.185 → nearest downbeat 22.0
    assert ed.peak_lands_at == pytest.approx(10.1, abs=1e-3)   # within max_peak_shift of the climax
    assert len(ed.segments) == 1 and ed.segments[0].length == 15.0
    assert ed.fade_in == 0.4 and ed.crossfade == 0.0


def test_early_peak_and_quiet_intro():
    ed = me.plan_edit(60.0, [0.5, 2.5], 15.0, peak_start=3.0, climax_start=9.9, intro_quiet=False, cfg=CFG,
                      fade_out=1.0)
    assert ed.in_point == 0.0 and any("early" in n for n in ed.notes) and ed.fade_in == 0.02
    # live ElevenLabs track: peak 0.25 s before the climax is within max_peak_shift, so it is not reported
    ed = me.plan_edit(18.0, [1.9, 3.8], 15.0, peak_start=9.311, climax_start=9.558, intro_quiet=False, cfg=CFG,
                      fade_out=1.0)
    assert ed.in_point == 0.0 and not any("early" in n for n in ed.notes)
    ed = me.plan_edit(60.0, [1.5, 3.5], 15.0, None, None, intro_quiet=True, cfg=CFG, fade_out=1.0)
    assert ed.in_point == 1.5


def test_short_track_loops_on_bars_and_fills_the_video():
    downs = [i * 2.0 for i in range(5)]  # 10 s track, bars every 2 s
    ed = me.plan_edit(10.0, downs, 15.0, None, None, intro_quiet=False, cfg=CFG, fade_out=1.0)
    out_len = sum(s.length for s in ed.segments) - ed.crossfade * (len(ed.segments) - 1)
    assert len(ed.segments) == 2 and ed.crossfade == 0.25
    assert out_len == pytest.approx(15.0, abs=1e-3)
    assert ed.segments[0].src_out == 8.0             # loops back at the last downbeat
    assert ed.segments[1].dst_start == pytest.approx(7.75, abs=1e-3)


def test_ducking_envelope_golden_and_expression():
    iv = me.speech_intervals([(1.0, 2.0), (2.2, 3.0), (6.0, 7.0)], merge_gap=0.4)
    assert iv == [(1.0, 3.0), (6.0, 7.0)]
    f = lambda t: me.duck_gain_db(t, iv, -12.0, 0.12, 0.35)  # noqa: E731
    assert f(0.0) == 0.0 and f(1.5) == -12.0 and f(0.94) == pytest.approx(-6.0, abs=1e-6)
    assert f(3.175) == pytest.approx(-6.0, abs=1e-6) and f(4.0) == 0.0 and f(6.5) == -12.0
    expr = me.duck_expr(iv, -12.0, 0.12, 0.35)
    assert expr.startswith("pow(10,(-12.00*max(min(clip((t-0.880)/0.120,0,1)")
    assert me.duck_expr([], -12.0, 0.12, 0.35) is None


# ----------------------------------------------------------------------------- voiceover timing
def test_fit_to_speech_takes_time_from_next_slot():
    lengths = [2.0, 3.0, 2.5]
    ranges = [(1.0, 3.0), (1.5, 4.0), (1.5, 4.0)]
    new, notes = beats.fit_to_speech(lengths, ranges, [9, 9, 9], [2.6, 1.0, 0.0])
    assert new == [2.6, 2.4, 2.5] and notes[0]["reason"] == "voiceover"
    new, _ = beats.fit_to_speech(lengths, ranges, [9, 9, 9], [3.6, 0.0, 0.0])   # capped by the template max
    assert new[0] == 3.0
    new, _ = beats.fit_to_speech(lengths, ranges, [9, 9, 9], [2.6, 2.9, 0.0])   # next slot keeps its own need
    assert new == [2.1, 2.9, 2.5]


def test_parse_provider_timestamps_and_align_script():
    ws = parse_timestamps([{"text": "Build", "start": 0.1, "end": 0.4}, {"word": "your", "start_time": 0.45,
                                                                         "end_time": 0.6}])
    assert ws == [Word("Build", 0.1, 0.4), Word("your", 0.45, 0.6)]
    ms = parse_timestamps([{"text": "Play", "start_ms": 100, "end_ms": 400}])
    assert ms == [Word("Play", 0.1, 0.4)]
    al = parse_timestamps({"characters": list("Hi you"), "character_start_times_seconds": [0, .1, .2, .3, .4, .5],
                           "character_end_times_seconds": [.1, .2, .3, .4, .5, .6]})
    assert [w.text for w in al] == ["Hi", "you"]
    # Fal returns a list of alignment chunks (live response shape); chunk-relative times follow the previous chunk
    fal = parse_timestamps([
        {"characters": list(" Plan"), "character_start_times_seconds": [0, .03, .1, .2, .3],
         "character_end_times_seconds": [.03, .1, .2, .3, .4]},
        {"characters": list(" hex."), "character_start_times_seconds": [0, .1, .2, .3, .4],
         "character_end_times_seconds": [.1, .2, .3, .4, .5]}])
    assert [(w.text, w.start) for w in fal] == [("Plan", 0.03), ("hex.", 0.5)]
    asr = [Word("build", 0.1, 0.4), Word("you're", 0.45, 0.7), Word("path", 0.8, 1.1)]
    out = align_words("Build your path.", asr)
    assert [w.text for w in out] == ["Build", "your", "path."]
    assert out[0].start == 0.1 and out[2].start == 0.8
    assert 0.4 <= out[1].start <= out[1].end <= 0.8   # unmatched word spread between its neighbours


def test_edit_beats_follow_in_point_and_loops():
    from app.p4_planning.audio.service import edit_beats

    downs = [i * 2.0 for i in range(5)]
    an = {"measurements": {"beats": [i * 0.5 for i in range(20)], "downbeats": downs}}
    ed = me.plan_edit(10.0, downs, 15.0, None, None, intro_quiet=False, cfg=CFG, fade_out=1.0)
    beats, dbs = edit_beats(ed, an)
    assert beats[:3] == [0.0, 0.5, 1.0] and dbs[:2] == [0.0, 2.0]
    assert 7.75 in dbs and max(beats) <= 15.0          # second pass of the loop starts at 7.75 s on a downbeat
    ed2 = me.plan_edit(60.0, [i * 2.0 for i in range(30)], 15.0, 32.1, 9.915, False, CFG, 1.0)
    b2, d2 = edit_beats(ed2, {"measurements": {"beats": [i * 0.5 for i in range(120)],
                                               "downbeats": [i * 2.0 for i in range(30)]}})
    assert d2[0] == 0.0 and 10.0 in d2                  # track downbeat 32.0 s → output 10.0 s


def test_place_lines_never_overlap_and_stay_inside_the_video():
    # a live plan's shape: line 2 runs 47 ms into line 3's anchor
    starts, fits = beats.place_lines([0.15, 1.95, 3.398], [1.495, 1.495, 1.39], 15.0, 0.1)
    assert starts == [0.15, 1.95, 3.545] and fits
    # the last line would end past the video: lines are pulled back, keeping the gap
    starts, fits = beats.place_lines([0.0, 2.0, 4.9], [2.0, 2.0, 1.5], 6.0, 0.1)
    assert starts == [0.0, 2.1, 4.5] and fits
    # not enough room for all lines: report it, never start before 0
    starts, fits = beats.place_lines([0.0, 1.0], [3.0, 3.0], 5.0, 0.1)
    assert starts[0] == 0.0 and not fits


def test_snap_hints_uses_requested_sections_on_downbeats():
    downbeats = [1.927, 3.785, 5.619, 7.477, 9.311, 11.169, 12.98]
    # live ElevenLabs track (18.05 s): requested starts 3.0 / 9.558 / 12.558
    b = ma.snap_hints([3.0, 9.558, 12.558], downbeats, 18.051, 1.0, 2.0)
    assert b == [0.0, 3.785, 9.311, 12.98, 18.051]
    # too far from any downbeat: the requested start stays; too close to the previous bound: dropped
    assert ma.snap_hints([5.0, 6.0], [1.0, 9.0], 12.0, 1.0, 2.0) == [0.0, 5.0, 12.0]


def test_snap_hints_never_drops_a_requested_section_by_snapping():
    """Regression: on a double-time grid 9.558 snapped to 10.19 and 12.558 to 11.63, 1.44 s apart, so the
    requested peak section (9.558-12.558) was dropped. A snap that would leave a section too short keeps the
    requested time."""
    doubled = [1.51, 2.97, 4.41, 5.85, 7.29, 8.75, 10.19, 11.63]
    b = ma.snap_hints([3.0, 9.558, 12.558], doubled, 18.051, 1.0, 2.0)
    assert len(b) == 5 and b[1] == 2.97 and b[3] - b[2] >= 2.0 and 12.558 in b


def test_fold_tempo_picks_the_octave_nearest_the_requested_bpm():
    tol = ma.load_settings("audio").get("music_analysis")["tempo_octave_tolerance"]
    assert ma.fold_tempo(161.5, 82.9, tol) == pytest.approx(80.75)   # double time
    assert ma.fold_tempo(56.0, 112.6, tol) == pytest.approx(112.0)   # half time
    assert ma.fold_tempo(112.3, 83.0, tol) == 112.3                   # another tempo, kept
    assert ma.fold_tempo(112.3, 112.6, tol) == 112.3                  # already right
    assert ma.fold_tempo(150.0, 82.9, tol) == 150.0                   # 75 is outside the tolerance
    assert ma.fold_tempo(161.5, None, tol) == 161.5                   # no hint (library track without BPM)


def test_music_cost_estimate_counts_composition_plan_length():
    args = {"composition_plan": {"sections": [{"duration_ms": 9000}, {"duration_ms": 9000}]}}
    assert mp.estimate_cost("fal-ai/elevenlabs/music", args) == 0.6   # 18 s, billed per started minute
