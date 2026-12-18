"""Audio pure rules: subtitles from word timestamps (±100 ms), SRT/ASS, speech filter, beat alignment,
license normalisation (R9), voiceover word limits."""
import pytest

from app.core.rules import load_settings
from app.p4_planning.audio.beats import align_cuts, beat_grid
from app.p4_planning.audio.libraries import allowed, normalise_license
from app.p4_planning.audio.script import SlotBrief, validate_audio, word_limit
from app.p4_planning.audio.subtitles import Word, build_cues, keep_speech, to_ass, to_srt, words_from_alignment


def test_words_from_alignment_keep_exact_times_with_offset():
    text = "Build your village"
    chars = list(text)
    starts = [i * 0.05 for i in range(len(chars))]
    ends = [s + 0.05 for s in starts]
    w = words_from_alignment(chars, starts, ends, offset=2.0)
    assert [x.text for x in w] == ["Build", "your", "village"]
    assert w[0].start == pytest.approx(2.0) and w[1].start == pytest.approx(2.0 + 6 * 0.05)
    assert w[-1].end == pytest.approx(2.0 + len(chars) * 0.05)


def test_cues_respect_line_length_duration_and_pauses_without_moving_words():
    st = load_settings("audio").get("subtitles")
    words = [Word(f"word{i}", i * 0.4, i * 0.4 + 0.3) for i in range(20)]
    words.append(Word("after", 20 * 0.4 + 1.0, 20 * 0.4 + 1.3))  # pause -> new cue
    cues = build_cues(words, st["max_chars_per_line"], st["max_lines"], st["max_cue_sec"], st["min_cue_sec"])
    assert all(c.end - c.start <= st["max_cue_sec"] + 1e-6 for c in cues)
    assert all(len(line) <= st["max_chars_per_line"] for c in cues for line in c.text.split("\n"))
    assert all(len(c.text.split("\n")) <= st["max_lines"] for c in cues)
    starts = {round(w.start, 3) for w in words}
    assert all(c.start in starts for c in cues)  # cue starts are word starts: timing error 0 ≤ ±100 ms
    assert cues[-1].text == "after"
    assert all(a.end <= b.start for a, b in zip(cues, cues[1:], strict=False))


def test_srt_and_ass_format():
    cues = build_cues([Word("Hello", 1.0, 1.4), Word("there", 1.5, 2.0)], 32, 2, 3.0, 0.6)
    srt = to_srt(cues)
    assert srt.startswith("1\n00:00:01,000 --> 00:00:02,000\nHello there\n")
    ass = to_ass(cues, 1080, 1920, load_settings("audio").get("subtitles"))
    assert "PlayResY: 1920" in ass and "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Hello there" in ass
    st = load_settings("audio").get("subtitles")
    wide = to_ass(cues, 1920, 1080, st)
    assert "PlayResX: 1920" in wide and f",{round(st['font_size_share'] * 1080)}," in wide  # no stretching
    reels = to_ass(cues, 1080, 1920, st, bottom_safe=0.35)
    margin = int(reels.split("Style: Default,")[1].splitlines()[0].split(",")[-2])
    assert margin >= 0.35 * 1920  # above the Reels UI zone


def test_speech_filter_drops_hallucinated_segments():
    cfg = load_settings("audio").get("transcript_filter")
    segs = [{"text": "You", "no_speech_prob": 0.9, "avg_logprob": -1.5},
            {"text": "Oh", "no_speech_prob": 0.1, "avg_logprob": -0.2},
            {"text": "Build your village today", "no_speech_prob": 0.05, "avg_logprob": -0.3}]
    assert [s["text"] for s in keep_speech(segs, cfg)] == ["Build your village today"]


def test_beat_alignment_moves_cuts_only_within_tolerance_and_ranges():
    lengths = [2.0, 3.0, 3.0]
    ranges = [(1.0, 3.0), (1.5, 4.0), (1.5, 4.0)]
    beats = beat_grid(120, 10)  # every 0.5 s
    assert align_cuts(lengths, ranges, [8, 8, 8], beats, 0.25)[1] == []  # cuts already on beats
    new, notes = align_cuts([2.1, 3.0, 2.9], ranges, [8, 8, 8], beats, 0.25)
    assert new == [2.0, 3.0, 3.0] and notes[0]["to"] == 2.0
    assert sum(new) == pytest.approx(8.0)
    # the move would push slot 1 above its range -> no change
    new, notes = align_cuts([2.9, 3.0, 2.0], [(1.0, 2.9), (1.5, 4.0), (1.5, 4.0)], [8, 8, 8], beats, 0.25)
    assert new[0] == 2.9 or new[0] <= 2.9
    # clip too short to extend -> no change
    new, _ = align_cuts([2.1, 3.0], [(1.0, 3.0), (1.5, 4.0)], [2.1, 8], [2.4], 0.4)
    assert new == [2.1, 3.0]


def test_license_normalisation_and_allow_list():
    assert normalise_license("http://creativecommons.org/publicdomain/zero/1.0/") == "cc0"
    assert normalise_license("https://creativecommons.org/licenses/by/4.0/") == "by"
    assert normalise_license("Attribution NonCommercial") == "other"
    assert normalise_license("by-sa") == "other" and not allowed("other")
    assert allowed("cc0") and allowed("by") and allowed("pdm") and not allowed(None)


def test_openverse_search_backs_off_and_accepts_missing_category():
    import httpx

    from app.p4_planning.audio.libraries import OpenverseLibrary

    seen = []

    def handler(req):
        q = req.url.params["q"]
        seen.append(q)
        assert "category" not in req.url.params
        if len(q.split()) > 2:
            return httpx.Response(200, json={"results": []})
        return httpx.Response(200, json={"results": [
            {"id": 1, "title": "A", "license": "by", "url": "https://x/a.mp3", "duration": 30000, "category": None},
            {"id": 2, "title": "B", "license": "cc0", "url": "https://x/b.mp3", "duration": 1000,
             "category": "sound_effect"},
            {"id": 3, "title": "C", "license": "by-nc", "url": "https://x/c.mp3", "duration": 30000,
             "category": "music"}]})

    lib = OpenverseLibrary(httpx.Client(transport=httpx.MockTransport(handler)))
    out = lib.search("epic fantasy strategy orchestral", category="music", limit=5)
    assert seen == ["epic fantasy strategy orchestral", "epic fantasy strategy", "epic fantasy"]
    assert [c.external_id for c in out] == ["1"]  # SFX category dropped, by-nc not allowed (R9)


def test_on_screen_text_wrap_is_balanced():
    from app.p5_render.ffmpeg import wrap

    assert wrap("Build your world, hex by hex", 24) == "Build your world,\nhex by hex"
    assert wrap("Play Hexlon", 24) == "Play Hexlon"
    assert all(len(x) <= 24 for x in wrap("Choose your unique path to victory today friend", 24).split("\n"))


def test_voiceover_lines_must_fit_slot_and_avoid_claims():
    vo = load_settings("audio").get("voiceover")
    wps, lead = vo["words_per_second_max"], vo["lead_in_sec"]
    slots = [SlotBrief(1, "hook", 2.0, "", None, True), SlotBrief(2, "establishing", 3.0, "", None, False)]
    lim = word_limit(2.0, wps, lead)
    ok = {"lines": [{"slot": 1, "text": " ".join(["go"] * lim)}, {"slot": 2, "text": ""}], "music_query": "epic",
          "tempo_bpm": [100, 120], "sfx": []}
    terms = load_settings("selection").get("claim_terms")
    assert validate_audio(ok, slots, wps, lead, terms, 3) == []
    long = {**ok, "lines": [{"slot": 1, "text": " ".join(["go"] * (lim + 1))}]}
    assert any("words, at most" in e for e in validate_audio(long, slots, wps, lead, terms, 3))
    voiced = {**ok, "lines": [{"slot": 2, "text": "hello"}]}
    assert any("has no voiceover" in e for e in validate_audio(voiced, slots, wps, lead, terms, 3))
    assert any("tempo_bpm" in e for e in validate_audio({**ok, "tempo_bpm": [100]}, slots, wps, lead, terms, 3))
    claim = {**ok, "lines": [{"slot": 1, "text": "Guaranteed fun"}]}
    assert any("claim" in e for e in validate_audio(claim, slots, wps, lead, terms, 3))


def test_two_pass_loudness_uses_one_static_gain_and_limits_only_when_needed():
    from app.p5_render.ffmpeg import two_pass_filter

    ld = {k: v for k, v in load_settings("render").get("loudness").items()}
    quiet = {"input_i": -20.0, "input_tp": -12.0, "input_lra": 5.0}
    af, info = two_pass_filter(quiet, ld, 48000)
    assert info["gain_db"] == pytest.approx(ld["lufs_target"] + 20.0) and not info["limiter"]
    assert "alimiter" not in af and "loudnorm" not in af
    peaky = {"input_i": -20.0, "input_tp": -3.0, "input_lra": 5.0}  # +6 dB would put peaks at +3 dBTP
    af, info = two_pass_filter(peaky, ld, 48000)
    assert info["limiter"] and "alimiter" in af and "level=disabled" in af
    ceiling = 10 ** ((ld["true_peak"] - ld["limiter_headroom_db"]) / 20)
    assert f"limit={ceiling:.4f}" in af
    # true-peak limiting: oversampled before the limiter, back to the output rate after it (regression)
    up = f"aresample={48000 * ld['limiter']['oversample']}"
    assert af.index(up) < af.index("alimiter") < af.index("aresample=48000,")
    # make-up gain goes into the limiter on top of the static gain
    _, info = two_pass_filter(peaky, ld, 48000, 1.5)
    assert info["gain_db"] == pytest.approx(ld["lufs_target"] + 20.0 + 1.5) and info["makeup_db"] == 1.5


def test_limiter_makeup_raises_gain_by_the_measured_shortfall_within_the_cap():
    """The limiter takes loudness from peaky sound, so a make-up gain adds the measured shortfall."""
    from app.p5_render.ffmpeg import limiter_makeup

    ld = load_settings("render").get("loudness")
    mk, target = ld["limiter"]["makeup"], ld["lufs_target"]
    assert limiter_makeup(0.0, target - 1.6, ld) == pytest.approx(1.6)  # a measured creative: -15.6 -> +1.6 dB
    assert limiter_makeup(1.6, target - 0.7, ld) == pytest.approx(2.3)  # second round adds the rest
    assert limiter_makeup(0.0, target - mk["tolerance_lu"], ld) is None  # inside tolerance: stop
    assert limiter_makeup(0.0, target + 0.5, ld) is None  # too loud is the true-peak correction's job
    assert limiter_makeup(0.0, target - 10.0, ld) == pytest.approx(mk["max_db"])  # capped
    assert limiter_makeup(mk["max_db"], target - 2.0, ld) is None
    assert limiter_makeup(0.0, None, ld) is None


def test_effective_lufs_counts_the_true_peak_cut():
    from app.p5_render.ffmpeg import effective_lufs

    ld = load_settings("render").get("loudness")
    assert effective_lufs({"integrated_lufs": -14.2, "true_peak_dbfs": -2.0}, ld) == pytest.approx(-14.2)
    over = {"integrated_lufs": -14.2, "true_peak_dbfs": ld["true_peak"] + 0.5}
    assert effective_lufs(over, ld) == pytest.approx(-14.2 - 0.5 - ld["true_peak_margin_db"])
    assert effective_lufs({"integrated_lufs": None, "true_peak_dbfs": -1.0}, ld) is None


@pytest.mark.parametrize("bed,burst,improves", [(0.08, 0.01, True), (0.05, 0.02, False)])
def test_normalize_loudness_make_up_on_limited_peaky_audio(tmp_path, bed, burst, improves):
    """End to end on synthetic peaky audio (a quiet tone with short loud bursts), like game sound. The make-up gain
    brings the limited mix closer to the target; when more limiting lowers the gated loudness instead (short
    bursts), the round without make-up is kept, never a worse one."""
    import copy
    import shutil

    from app.p5_render import ffmpeg as ff

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    cfg = load_settings("render")
    cfg = {"output": cfg.get("output"), "loudness": cfg.get("loudness")}
    ld = cfg["loudness"]
    src = tmp_path / "src.mkv"
    expr = rf"{bed}*sin(2*PI*220*t)+0.9*sin(2*PI*900*t)*lt(mod(t\,0.5)\,{burst})"
    ff.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:r=30:d=8",
            "-f", "lavfi", "-i", f"aevalsrc={expr}:d=8:s=48000:c=stereo",
            "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-c:a", "pcm_s16le", str(src)])

    def run(rounds):
        c = copy.deepcopy(cfg)
        c["loudness"]["limiter"]["makeup"]["rounds"] = rounds
        mix, out = tmp_path / "mix.mkv", tmp_path / f"out{rounds}.mp4"
        shutil.copy(src, mix)
        info = ff.normalize_loudness(mix, out, c)
        assert not list(tmp_path.glob(f"out{rounds}_r*"))  # rounds not kept are removed
        return info, abs(ld["lufs_target"] - ff.effective_lufs(ff.measure_loudness(out), ld))

    base_info, base_miss = run(0)
    info, miss = run(ld["limiter"]["makeup"]["rounds"])
    assert base_info["limiter"] and info["limiter"]
    if improves:
        assert info["makeup_db"] > 0 and miss < base_miss - 0.5
    else:
        assert info["makeup_db"] == 0 and info["makeup_tried_db"] > 0 and miss == pytest.approx(base_miss, abs=0.1)
