"""Emotion control against a monotone read: tag catalogue, emphasis limits, best of N
takes, the N-5 between-sentence measures, and tags kept out of the word timings."""

from app.core.rules import load_settings
from app.p4_planning.audio import delivery as D
from app.p4_planning.audio import naturalness as nat
from app.p4_planning.audio import tts as T

V4 = "elevenlabs/tts/eleven-v4"


def _cfg():
    return load_settings("audio").get("voiceover_delivery")


def test_catalogue_is_closed_and_per_model():
    cfg = _cfg()
    cat = D.catalogue(cfg, "tr", V4)
    assert {"curious", "confident", "excited", "warm"} <= set(cat)
    assert all(set(v["stages"]) <= set(cfg["arc"]) for v in cat.values())
    assert D.catalogue(cfg, "tr", "fal-ai/elevenlabs/tts/multilingual-v2") == {}
    tags, notes = D.clean_tags(["excited", "[Excited]", "[angry]", "curious", "warm"], cfg, "tr", V4)
    assert tags == ["[excited]", "[curious]"][: cfg["max_tags_per_sentence"]]
    assert any("[angry]" in n for n in notes)


def test_emphasis_is_limited_per_sentence():
    cfg = _cfg()
    s, notes = D.limit_emphasis("Kollar SIKICA ve İNANILMAZ sağlam... gerçekten... öyle.", cfg, "tr")
    assert "SIKICA" in s and "inanılmaz" in s and s.count("...") == 1 and notes
    assert D.limit_emphasis("360 DERECE dönüyor.", cfg)[0] == "360 DERECE dönüyor."  # digits are not emphasis


def test_tag_spans_stay_out_of_the_words():
    chunk = {"characters": list("[curious] Elinde mi?"),
             "character_start_times_seconds": [0.0] * 10 + [0.1 + 0.05 * i for i in range(10)],
             "character_end_times_seconds": [0.06] * 10 + [0.15 + 0.05 * i for i in range(10)]}
    raw = T.parse_timestamps([chunk])
    assert raw[0].text == "[curious]"
    ws = T.align_words(T.strip_tags("[curious] Elinde mi?"), raw)
    assert [w.text for w in ws] == ["Elinde", "mi?"] and ws[0].start == 0.1


def test_best_of_n_picks_the_livelier_take_that_passes():
    cfg = _cfg()
    flat = {"cer": 0.01, "syllables_per_sec": 5.6, "f0_std_st": 3.0, "between_pitch_std_st": 0.8,
            "between_energy_std_db": 0.9}
    lively = {**flat, "f0_std_st": 5.0, "between_pitch_std_st": 3.0, "between_energy_std_db": 2.5}
    garbled = {**lively, "cer": 0.2, "between_pitch_std_st": 6.0}
    k, rows = D.choose_take([flat, garbled, lively], cfg, (5.5, 7.0))
    assert k == 2 and not rows[1]["pass"] and "character error" in rows[1]["reason"]
    k, _ = D.choose_take([{**flat, "cer": 0.3}, {**lively, "cer": 0.4}], cfg, (5.5, 7.0))  # none passes: the
    assert k == 0                                                         # clearer read wins on the error term


def test_best_of_n_puts_a_take_under_the_n5_floor_after_the_ones_that_clear_it():
    # a take read at 8.82 st against the 8.9 N-5 range floor must not rank first: the listener may pass it, and
    # the plan then fails N-5 although two other takes clear it
    cfg = _cfg()
    base = {"cer": 0.01, "syllables_per_sec": 5.6, "f0_std_st": 4.0, "between_pitch_std_st": 2.3,
            "between_energy_std_db": 3.1}
    takes = [{**base, "sentence_pitch_range_st": 8.82}, {**base, "sentence_pitch_range_st": 9.23,
                                                         "between_pitch_std_st": 1.4},
             {**base, "sentence_pitch_range_st": 10.23, "between_pitch_std_st": 1.9}]
    floors = {"sentence_pitch_range_st": 8.9}
    k, rows = D.choose_take(takes, cfg, (5.5, 7.0), floors)
    assert k == 2 and D.rank(rows) == [2, 1, 0] and "N-5" in rows[0]["reason"]
    assert D.choose_take(takes, cfg, (5.5, 7.0))[0] == 0       # without the floors: the first, as before


def test_cer_ignores_case_and_punctuation():
    assert D.cer("Kollar SIKICA kavrıyor!", "kollar sıkıca kavrıyor") == 0.0
    assert D.cer("abc", "abd") == round(1 / 3, 4)


def test_sentence_spans():
    w = [("Elinde", 0.0, 0.3), ("mi?", 0.3, 0.5), ("Şuna", 0.8, 1.0), ("bak...", 1.0, 1.3), ("Bitti", 1.5, 1.8)]
    assert nat.sentence_spans(w) == [(0.0, 0.5), (0.8, 1.3), (1.5, 1.8)]


def test_take_groups_clean_tags_limit_emphasis_and_lead_the_read():
    from app.p4_planning.audio import voiceover as vomod

    planned = {"mode": "narration", "sentences": [
        {"text": "Telefonun elinde mi?", "anchor": {"slot_id": 11, "kind": "start"}, "tags": ["curious"]},
        {"text": "Kollar SIKICA ve ÇOK sağlam... gerçekten...", "anchor": None, "tags": ["angry"]},
        {"text": "Hemen sipariş ver!", "anchor": {"slot_id": 12, "kind": "start"}, "tags": ["[warm]", "excited"]}]}
    dv = {"cfg": _cfg(), "lang": "tr", "model": V4}
    g, notes = vomod.take_groups([], {11: 0, 12: 1}, planned, True, {}, dv)
    assert g[0].spoken.startswith("[energetic, fast-paced] [curious] Telefonun elinde mi?")
    assert "[angry]" not in g[0].spoken and "çok" in g[0].text and g[0].text.count("...") == 1
    assert g[1].spoken == "[warm] Hemen sipariş ver!" and g[1].text == "Hemen sipariş ver!"
    assert any("[angry]" in n for n in notes) and any("ÇOK" in n for n in notes)
    v3, _ = vomod.take_groups([], {11: 0, 12: 1}, planned, True, {}, {**dv, "model": "fal-ai/elevenlabs/tts/eleven-v3"})
    assert "[" not in " ".join(x.spoken for x in v3)                        # v3 reads no tags here


def test_take_seeds_fit_the_budget():
    from app.p4_planning.audio.service import take_seeds

    class Fake:
        def __init__(self, seed, usd):
            self.seed, self.usd = seed, usd

        def supports_seed(self):
            return self.seed

        def estimate_usd(self, text):
            return self.usd

    cfg = _cfg()
    assert take_seeds(cfg, Fake(True, 0.027), "x") == [11, 22, 33]
    assert take_seeds(cfg, Fake(True, 0.045), "x") == [11, 22]               # 0.10 pays for two
    assert take_seeds(cfg, Fake(True, 0.07), "x") == [] == take_seeds(cfg, Fake(False, 0.01), "x")
    assert take_seeds({**cfg, "enabled": False}, Fake(True, 0.01), "x") == []


def test_tempo_fit_speeds_a_slow_v4_take(tmp_path):
    import subprocess

    from app.p4_planning.audio.service import fit_tempo
    from app.p4_planning.audio.subtitles import Word

    src = tmp_path / "take.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=f=150:d=2", str(src)], check=True)
    words = [Word("Telefonu", 0.0, 0.9), Word("takıyorsun.", 0.9, 2.0)]   # 7 syllables in 2 s: 3.5 per s
    sp = T.Speech(src, 2.0, words, "v", V4)
    fit, rep = fit_tempo(sp, _cfg(), "tr", T.storage.abspath("plans/0/audio/fit_test.wav"))
    assert rep["ratio"] == 1.05 and fit.words[-1].end == round(2.0 / 1.05, 3)
    assert abs(T._audio_duration(fit.path) - 2.0 / 1.05) < 0.05
    same, none = fit_tempo(T.Speech(src, 2.0, words, "v", "fal-ai/elevenlabs/tts/eleven-v3"), _cfg(), "tr",
                           tmp_path / "x.wav")
    assert none is None and same.path == src                                # only the calibrated model


def test_v4_request_carries_seed_and_similarity(monkeypatch):
    calls = []

    class Res:
        data = {}
        usage = {}

    def run(model, args, task, download_dir):
        calls.append(args)
        return Res()

    f = T.storage.abspath("plans/0/audio/probe_v4.mp3")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"x")
    monkeypatch.setattr(T.fal_adapter, "enabled", lambda: True)
    monkeypatch.setattr(T.fal_adapter, "run", run)
    monkeypatch.setattr(T.fal_adapter, "audio_file", lambda res, keys: T.storage.relpath(f))
    monkeypatch.setattr(T, "_audio_duration", lambda p: 0.8)
    monkeypatch.setattr(T, "whisper_words", lambda p, lang: [])
    t = T.FalTTS()
    monkeypatch.setattr(t, "model", lambda: V4)
    assert t.supports_seed() and t.supports_tags()
    t.synthesize("[curious] Elinde mi?", T.storage.abspath("plans/0/audio/c.mp3"), None, "tr", seed=22)
    assert calls[-1]["seed"] == 22 and calls[-1]["similarity_boost"] == 0.75 and calls[-1]["language_code"] == "tr"


def test_measures_are_plain_floats():
    import numpy as np

    m = nat.speech_measures([("Telefonu", np.float64(0.0), np.float64(0.9)), ("tak.", np.float64(1.0),
                                                                              np.float64(1.5))], "tr")
    assert type(m["syllables_per_sec"]) is float and type(m["max_word_gap_sec"]) is float


def _takes(tmp_ids=(0, 1, 2)):
    from app.p4_planning.audio.subtitles import Word

    return {k: T.Speech(T.storage.abspath(f"plans/0/audio/t{k}.mp3"), 2.0, [Word("Bitti.", 0.0, 0.4)], "v",
                        "fal-ai/elevenlabs/tts/eleven-v3") for k in tmp_ids}


def _report():
    return {"chosen": 0, "chosen_by": "code", "order": [2, 0, 1],
            "takes": [{"take": i, "pass": True, "score": 1.0, "reason": "passes"} for i in range(3)]}


def test_listener_gate_takes_the_first_take_that_passes(monkeypatch):
    from app.p3_analysis import narration_review as nr
    from app.p4_planning.audio import service as svc

    heard = []

    def listen(path, lang):
        heard.append(path.name)
        ok = path.name == "t0.mp3"
        return {"verdict": {"pass": ok, "failed": [] if ok else ["narration_flow"], "warnings": []},
                "answers": {"narration_flow": "continuous" if ok else "separate_fragments"},
                "model_version": "m", "versions": {"instruction": "narration_review.md@1.1"}, "cost_usd": 0.02}

    monkeypatch.setattr(nr, "listen_file", listen)
    rep = _report()
    sp, _ = svc.listen_pick(_takes(), [2, 0, 1], _cfg(), "tr", rep, lambda k: None)
    # the delivery gate's rule (majority of 5): a failing take stops after 3 fails, a passing one is heard 5 times
    assert heard == ["t2.mp3"] * 3 + ["t0.mp3"] * 5 and sp.path.name == "t0.mp3"
    assert rep["takes"][0]["listener"]["verdicts"] == [True] * 5 and rep["takes"][2]["listener"]["calls"] == 3
    assert rep["chosen"] == 0 and rep["chosen_by"].startswith("listener")
    assert rep["takes"][2]["listener"]["failed"] == ["narration_flow"] and rep["takes"][0]["listener"]["pass"]
    assert "listener" not in rep["takes"][1]                                   # never heard


def test_listener_gate_decides_a_wavering_take_by_the_majority(monkeypatch):
    # the same cached take can pass and then fail narration_flow, so the majority decides
    from app.p3_analysis import narration_review as nr
    from app.p4_planning.audio import service as svc

    good = {"narration_flow": "one_continuous_read", "tone_variation": "yes"}
    seq = {"t2.mp3": iter([True, False, True, False, True]), "t0.mp3": iter([False, True, False, False])}

    def listen(path, lang):
        ok = next(seq[path.name])
        ans = good if ok else good | {"narration_flow": "separate_fragments"}
        return {"verdict": nr.verdict(ans, set()), "answers": ans, "model_version": "m", "versions": {},
                "cost_usd": 0.02}

    monkeypatch.setattr(nr, "listen_file", listen)
    rep = _report()
    sp, _ = svc.listen_pick(_takes(), [0, 2, 1], _cfg(), "tr", rep, lambda k: None)
    t0, t2 = rep["takes"][0]["listener"], rep["takes"][2]["listener"]
    assert not t0["pass"] and t0["verdicts"] == [False, True, False, False] and t0["calls"] == 4
    assert t2["pass"] and t2["verdicts"] == [True, False, True, False, True] and t2["cost_usd"] == 0.1
    assert t2["parts"]["narration_flow"]["votes"] == 3 and sp.path.name == "t2.mp3" and rep["chosen"] == 2


def test_listener_gate_flags_when_none_passes_and_stops_without_a_provider(monkeypatch):
    from app.core.llm.router import NoProviderAvailable
    from app.p3_analysis import narration_review as nr
    from app.p4_planning.audio import service as svc

    monkeypatch.setattr(nr, "listen_file", lambda p, lang: {"verdict": {"pass": False, "failed": ["tone_variation"]}})
    rep = _report()
    sp, _ = svc.listen_pick(_takes(), [2, 0, 1], _cfg(), "tr", rep, lambda k: None)
    assert sp.path.name == "t2.mp3" and rep["n11_flag"] and "no take passed" in rep["chosen_by"]
    assert all(r["listener"]["observed"] for r in rep["takes"])
    # such a pick never ships: the voiceover is rejected with the reasons
    rej = svc.n11_rejection(rep)
    assert rej["gate"] == "N-11" and rej["status"].startswith("rejected") and "tone_variation" in rej["reason"]
    assert len(rej["takes"]) == 3

    def down(p, lang):
        raise NoProviderAvailable("no key", [])

    monkeypatch.setattr(nr, "listen_file", down)
    rep = _report()
    sp, _ = svc.listen_pick(_takes(), [2, 0, 1], _cfg(), "tr", rep, lambda k: None)
    assert sp.path.name == "t2.mp3" and rep["chosen_by"] == "code; listener not observed" and not rep["n11_flag"]
    assert svc.n11_rejection(rep) is None   # not heard is not a rejection (the release gate decides)
    assert rep["takes"][2]["listener"]["observed"] is False and "listener" not in rep["takes"][0]   # stopped


def test_junction_steps_are_reported(tmp_path):
    import subprocess

    f = tmp_path / "two.wav"      # a quiet sentence, then a loud one
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "aevalsrc=if(lt(t\\,1)\\,0.05\\,0.5)*sin(2*PI*150*t):s=22050:d=2", str(f)], check=True)
    js = nat.junction_steps(str(f), [("Bir.", 0.1, 0.95), ("İki.", 1.05, 1.9)])
    assert len(js["junctions"]) == 1 and js["junction_loudness_step_max_lu"] > 15


def test_junction_steps_ignore_a_pause_inside_the_word_end(tmp_path):
    import subprocess

    f = tmp_path / "pause.wav"    # one level; the first sentence's last word 'ends' 0.4 s into the silence
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "aevalsrc=if(between(t\\,1\\,1.4)\\,0\\,0.3)*sin(2*PI*150*t):s=22050:d=2.4", str(f)], check=True)
    js = nat.junction_steps(str(f), [("Bir.", 0.1, 1.4), ("İki.", 1.4, 2.3)])
    assert abs(js["junction_loudness_step_max_lu"]) < 2


def test_brand_and_product_names_are_not_emphasis():
    cfg = _cfg()
    s, notes = D.limit_emphasis("VEXORA ile telefon HEMEN sabit, SÜPER.", cfg, "tr", ["VEXORA", "Vexora Tutucu"])
    assert s == "VEXORA ile telefon HEMEN sabit, süper." and len(notes) == 1    # the name is not the one CAPS word
    assert D.limit_emphasis("VEXORA ile HEMEN.", cfg, "tr")[0] == "VEXORA ile hemen."  # without names: counted


def test_numbers_compare_as_words():
    assert D.tr_number(360) == "üç yüz altmış" and D.tr_number(1000) == "bin" and D.tr_number(100) == "yüz"
    assert D.tr_number(2_345_019) == "iki milyon üç yüz kırk beş bin on dokuz" and D.tr_number(0) == "sıfır"
    said = " ".join(D.spell_numbers("%50 indirim, 1.250 TL, 3,5 saat").split())
    assert said == "yüzde elli indirim, bin iki yüz elli TL, üç virgül beş saat"
    assert D.spell_numbers("50% off", "en") == "50% off"
    # the script spells it out, Whisper writes digits; the read is correct
    assert D.cer("Bir: üç yüz altmış derece dönüyor.", "Bir 360 derece dönüyor") == 0.0
    assert D.cer("Yüzde elli indirim.", "%50 indirim") == 0.0 and D.cer("360 derece", "üç yüz altmış derece") == 0.0


def test_unusable_narration_blocks_the_previous_take(monkeypatch):
    # a model rewrite with planning errors must not be voiced: the build fails and the take already on the plan
    # is blocked, so the render's voiceover_ready refuses it
    from types import SimpleNamespace

    import pytest

    from app.p4_planning import narration
    from app.p4_planning.audio import service as svc

    meta = {"template": {"id": 1}, "voiceover": {"remaining_errors": ["e1"]},
            "audio": {"voiceover": {"status": "generated"}}}
    plan = SimpleNamespace(plan_id=1, brief_id=1, plan_meta=meta)
    db = SimpleNamespace(get=lambda *a: SimpleNamespace(), commit=lambda: None)
    monkeypatch.setattr(svc, "voiceover_story", lambda p, b: {"beats": {}})

    def refuse(db, p):
        raise narration.NarrationUnusable("plan 1: the narration (model) has 1 planning error(s) and is not voiced")

    monkeypatch.setattr(narration, "ensure_narration", refuse)
    monkeypatch.setattr(svc, "_set_meta", lambda p, **kw: p.plan_meta["audio"].update(kw))
    with pytest.raises(narration.NarrationUnusable):
        svc.build_ai_audio(db, plan)
    vo = plan.plan_meta["audio"]["voiceover"]
    assert vo["status"].startswith("blocked (narration)") and vo["blocked"]["errors"] == ["e1"]


def test_plan_errors_keep_only_planning_errors_with_the_contract_fields(monkeypatch):
    """The build reports the planning rules' error-level issues on the take's timeline; warnings are not errors.

    Each issue keeps rule, slots and message, the fields planning reads."""
    from app.p4_planning.audio import service as svc

    issues = [{"rule": "text_gap", "level": "error", "slots": [5, 6], "message": "no headline from 10.33 to 13.61 s",
               "extra": 1},
              {"rule": "claim", "level": "warning", "slots": [2], "message": "check"}]
    monkeypatch.setattr(svc, "recheck", lambda db, plan: issues)
    assert svc.plan_errors(None, None) == [{"rule": "text_gap", "slots": [5, 6],
                                            "message": "no headline from 10.33 to 13.61 s"}]
    monkeypatch.setattr(svc, "recheck", lambda db, plan: issues[1:])
    assert svc.plan_errors(None, None) == []


def test_the_read_as_placed_is_heard_again(monkeypatch, tmp_path):
    """A pick can pass the listener before the landing moves its pauses and fail narration_flow afterwards.

    The placed pieces are laid on the timeline and heard again by the delivery gate's rule (majority of 5). An observed
    fail rejects the voiceover; a listener that cannot hear does not."""
    import subprocess

    from app.core import storage
    from app.p3_analysis import narration_review as nr
    from app.p4_planning.audio import service as svc

    tmp_path = storage.abspath("test_placed")
    tmp_path.mkdir(parents=True, exist_ok=True)
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    for f in (a, b):
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=f=200:d=1", str(f)], check=True)
    pieces = [(1, a, 0.15, 1.0, []), (2, b, 2.5, 1.0, [])]
    dcfg = {"listener": {"enabled": True, "final": True}}
    answers = iter([True, False, False, True, False])
    heard = []
    good = {"narration_flow": "one_continuous_read"}

    def listen(path, lang):
        heard.append(path)
        ans = good if next(answers) else {"narration_flow": "separate_fragments"}
        return {"verdict": nr.verdict(ans, set()), "answers": ans, "cost_usd": 0.01}

    monkeypatch.setattr(nr, "listen_file", listen)
    fin = svc.listen_placed(pieces, 4.0, "tr", dcfg, tmp_path / "placed.wav")
    assert fin["verdicts"] == [True, False, False, True, False] and not fin["pass"]
    assert fin["failed"] == ["narration_flow"]
    import soundfile as sf

    assert heard == [tmp_path / "placed.wav"] * 5 and abs(sf.info(str(tmp_path / "placed.wav")).duration - 4.0) < 0.05
    assert svc.final_rejection(fin)["status"].startswith("rejected (N-11)")

    def deaf(path, lang):
        raise RuntimeError("no provider")

    monkeypatch.setattr(nr, "listen_file", deaf)
    fin = svc.listen_placed(pieces, 4.0, "tr", dcfg, tmp_path / "placed.wav")
    assert not fin["observed"] and svc.final_rejection(fin) is None
    assert svc.listen_placed(pieces, 4.0, "tr", {"listener": {"enabled": True}}, tmp_path / "x.wav") is None


def test_a_listener_call_that_errors_is_tried_again(monkeypatch, tmp_path):
    """One "Network is unreachable" must not leave a take unheard and the plan rejected."""
    from app.p3_analysis import narration_review as nr
    from app.p4_planning.audio import service as svc

    good = {"narration_flow": "one_continuous_read"}
    n = {"calls": 0}

    def flaky(path, lang):
        n["calls"] += 1
        if n["calls"] == 1:
            raise ConnectionError("Network is unreachable")
        return {"verdict": nr.verdict(good, set()), "answers": good, "cost_usd": 0.01}

    monkeypatch.setattr(nr, "listen_file", flaky)
    res = svc.listen_gate(tmp_path / "x.wav", "tr")
    assert res["observed"] and res["pass"] and res["calls"] == 5 and n["calls"] == 6

    def down(path, lang):
        raise ConnectionError("Network is unreachable")

    monkeypatch.setattr(nr, "listen_file", down)
    res = svc.listen_gate(tmp_path / "x.wav", "tr")
    assert not res["observed"] and len(res["errors"]) == 2 and not res["no_provider"]


def test_a_ready_build_clears_the_earlier_error(monkeypatch):
    """A ready rebuild does not carry the previous build's N-11 rejection in audio.error."""
    from types import SimpleNamespace

    from app.p4_planning.audio import service as svc

    plan = SimpleNamespace(plan_meta={"audio": {"status": "failed", "error": "no take passed the N-11 listener"}})
    db = SimpleNamespace(get=lambda m, i: plan, commit=lambda: None, rollback=lambda: None, close=lambda: None)
    monkeypatch.setattr(svc, "SessionLocal", lambda: db)
    monkeypatch.setattr(svc, "build_ai_audio", lambda d, p, s: None)
    svc.build_ai_audio_job(148)
    assert plan.plan_meta["audio"]["status"] == "ready" and plan.plan_meta["audio"]["error"] is None


def test_the_stored_plan_errors_follow_the_approval_recheck(monkeypatch):
    """At approval the stored plan errors and ready_for_approval follow the live recheck.

    Errors stored by the build may be fixed by later slot edits. The build's list stays under plan_errors_at_build
    (moved there for a plan built before the field); a plan whose audio was never built is left alone."""
    import types

    from app.p4_planning.audio import service as svc

    build = [{"rule": "text_coverage", "slots": [0, 1, 2], "message": "no headline from 2.30 to 5.46 s"}]
    plan = types.SimpleNamespace(plan_id=154, plan_meta={"audio": {"plan_errors": build, "ready_for_approval": False}})
    db = types.SimpleNamespace(commit=lambda: None)
    monkeypatch.setattr(svc, "recheck", lambda db_, plan_: [])
    out = svc.refresh_plan_errors_at_approval(db, plan, 1)
    a = plan.plan_meta["audio"]
    assert out == {"plan_errors": [], "plan_errors_at_build": build}
    assert a["plan_errors"] == [] and a["ready_for_approval"] is True and a["plan_errors_checked"] == "approval"
    assert a["plan_errors_at_build"] == build
    assert plan.plan_meta["change_log"][-1]["action"] == "plan_errors_at_approval"
    # a second approval (after reopen) keeps the build's list, not the approval's
    svc.refresh_plan_errors_at_approval(db, plan, 1)
    assert plan.plan_meta["audio"]["plan_errors_at_build"] == build
    # a live error is stored as it is (approval itself refuses it; the record says what was checked)
    err = {"rule": "text_on_word", "level": "error", "slots": [8], "message": "too late"}
    monkeypatch.setattr(svc, "recheck", lambda db_, plan_: [err])
    svc.refresh_plan_errors_at_approval(db, plan, 1)
    assert plan.plan_meta["audio"]["plan_errors"] == [{"rule": "text_on_word", "slots": [8], "message": "too late"}]
    assert plan.plan_meta["audio"]["ready_for_approval"] is False
    never = types.SimpleNamespace(plan_id=1, plan_meta={"audio": {}})
    assert svc.refresh_plan_errors_at_approval(db, never, 1) is None and never.plan_meta == {"audio": {}}
