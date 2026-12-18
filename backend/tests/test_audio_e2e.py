"""Audio end to end with fakes: AI audio plan (script with one correction round), licensed music selection with beat
alignment, voiceover via a fake TTS with timestamps → subtitles (C1 ±100 ms), UC12 script edit → FEEDBACK,
render mixes only licensed audio and burns subtitles; audio without a license record is refused (R9)."""
import json
import re
import subprocess

import pytest

from app.core import storage
from app.core.llm import registry
from app.core.llm.fake import FakeProvider
from app.core.rules import load_settings
from app.p4_planning.audio.subtitles import Word
from app.p4_planning.audio.tts import Speech
from tests.test_planning_e2e import _concept, _responder, av_video, library, queued  # noqa: F401  (fixtures)


def _sine(path, seconds, freq=220):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    f"sine=frequency={freq}:sample_rate=44100:duration={seconds}", str(path)], check=True)


HOOK_LINES = {"challenge": "Can you?", "curiosity": "How so?", "problem": "Stuck?", "list": "Three things",
              "pov": "My run"}


def _audio_responder(state):
    def r(system, parts, schema):
        text = parts[-1].text
        slots = re.findall(r"slot (\d+) · (\w+) · [\d.]+ s · (voiceover slot, at most (\d+) words|no voiceover)", text)
        cta = re.search(r"Call to action: (.+)", text).group(1)
        ang = re.search(r"hook angle: (\w+)", text)  # the hook line speaks from the angle
        hook = HOOK_LINES.get(ang.group(1)) if ang else None
        lines = []
        for n, role, kind, lim in slots:
            if kind.startswith("voiceover") and role == "closing" and cta != "(none)":
                lines.append({"slot": int(n), "text": cta})  # the closing line says the CTA out loud
            elif kind.startswith("voiceover") and role == "hook" and state["n"] and hook:
                lines.append({"slot": int(n), "text": hook})
            elif kind.startswith("voiceover"):
                k = int(lim) + (5 if state["n"] == 0 and role == "hook" else 0)  # first answer too long
                lines.append({"slot": int(n), "text": " ".join(["build"] * min(k, 2 if state["n"] else k))})
            else:
                lines.append({"slot": int(n), "text": ""})
        state["n"] += 1
        return {"lines": lines, "music_query": "epic orchestral adventure", "tempo_bpm": [100, 130],
                "sfx": [{"slot": 2, "query": "sword"}]}
    return r


def _voiceover_on(db, brief_id):
    """The voiceover is on only when the brief has voiceover settings."""
    from app.models import Brief

    db.get(Brief, brief_id).voiceover = {"voice": "Brian"}
    db.commit()


class FakeTTS:
    def __init__(self, *a, **k):
        pass

    def enabled(self):
        return True

    def estimate_usd(self, text):
        return 0.0

    name = "fake"

    def synthesize(self, text, dst, voice=None, lang=None):
        from app.p4_planning.audio.tts import strip_tags

        text = strip_tags(text)  # as the real provider: audio tags (the en lead tag) are not words
        dur = 0.4 * len(text.split())
        dst.parent.mkdir(parents=True, exist_ok=True)
        _sine(dst.with_suffix(".wav"), dur, 330)
        dst.with_suffix(".wav").replace(dst)
        words = [Word(w, round(i * 0.4, 3), round(i * 0.4 + 0.35, 3)) for i, w in enumerate(text.split())]
        return Speech(dst, dur, words, voice or "voice-x", "model-x")


def test_ai_audio_plan_music_voiceover_subtitles_and_render(client, library, queued, db, monkeypatch,  # noqa: F811
                                                            tmp_path):
    h, pid, brief_id, clips = library
    plan_state, audio_state = {"n": 0}, {"n": 0}
    fake = FakeProvider({"plan_selection": _responder(plan_state), "plan_concept": _concept,
                         "audio_plan": _audio_responder(audio_state)})
    registry.set_override(lambda task, fb: fake)
    _voiceover_on(db, brief_id)
    music_src = tmp_path / "music.wav"
    _sine(music_src, 15, 110)
    cand = {"provider": "openverse", "external_id": "abc", "title": "Epic", "license": "by",
            "license_url": "https://creativecommons.org/licenses/by/4.0/", "attribution_text": "\"Epic\" by X (BY)",
            "download_url": "https://example.invalid/epic.wav", "duration_sec": 15.0, "landing_url": None,
            "category": "music"}
    monkeypatch.setattr("app.p4_planning.audio.libraries.search_all",
                        lambda q, category="music", limit=None: {"query": q, "status": {"openverse": "ok (1)"},
                                                                 "candidates": [cand]})
    monkeypatch.setattr("app.p4_planning.audio.libraries.download",
                        lambda url, dst, client=None: (dst.parent.mkdir(parents=True, exist_ok=True),
                                                       dst.write_bytes(music_src.read_bytes())))
    monkeypatch.setattr("app.p4_planning.audio.service.get_tts", lambda project_id=None: FakeTTS())
    monkeypatch.setattr("app.api.audio_routes.enqueue", lambda *a, **k: None)
    try:
        from app.models import AudioFile, Plan
        from app.p4_planning.audio.service import build_ai_audio, use_track
        from app.p4_planning.service import build_plan
        plan_id = client.post(f"/api/briefs/{brief_id}/plans", headers=h, json={}).json()["plan_id"]
        build_plan(db, db.get(Plan, plan_id))
        assert client.post(f"/api/plans/{plan_id}/audio/ai", headers=h, json={}).status_code == 202
        out = build_ai_audio(db, db.get(Plan, plan_id))
        assert out["script"]["correction_rounds"] == 1 and out["voiceover"]["generated"]
        # planning errors on the timeline the take left are reported with the build
        from app.p4_planning.service import blocking_errors
        want = sorted((i.rule, i.message) for i in blocking_errors(db, db.get(Plan, plan_id)))
        assert sorted((e["rule"], e["message"]) for e in out["plan_errors"]) == want
        meta = db.get(Plan, plan_id).plan_meta["audio"]
        assert out["ready_for_approval"] is (not want) and meta["plan_errors"] == out["plan_errors"]
        assert meta["ready_for_approval"] is (not want)
        nr = out["voiceover"]["naturalness"]  # the audio-side naturalness measures are stored
        assert nr["vo_items"] >= 1 and nr["words"] > 0 and {c["gate"] for c in nr["checks"]} >= {"N-1", "N-2"}
        # no brief/project context text -> no block, no tag (R8 records None); no numbers -> no warning
        assert out["script"]["brief_context"] is None and out["script"]["fact_check"] == []
        # the default brief language; no voiceover.lang override -> no language warning, no placeholder
        assert out["script"]["language"] == "en" and out["script"]["language_warnings"] == []
        assert out["script"]["language_source"] in ("default", "brief.language")
        assert out["script"]["placeholders"] == [] and out["voiceover"]["language"] == "en"

        a = client.get(f"/api/plans/{plan_id}/audio", headers=h).json()
        assert a["mode"] == "ai" and a["subtitle_source"] == "voiceover"
        vo_items = [i for i in a["items"] if i["file"]["type"] == "voiceover"]
        assert vo_items and all(i["file"]["license"] == "generated" for i in vo_items)
        # C1: every cue starts at a voiceover word start (slot output start + lead-in + word offset)
        cues = a["subtitles"]["cues"]
        plan = client.get(f"/api/plans/{plan_id}", headers=h).json()
        slots = [s for seq in plan["sequences"] for s in seq["slots"]]
        starts, t = {}, 0.0
        for s in slots:
            starts[s["slot_id"]] = t
            t += s["length"]
        assert len(cues) >= 1
        if out["voiceover"]["mode"] == "take":  # one take; cues start on its spoken words
            from app.models import AudioItem
            vw = (db.get(Plan, plan_id).plan_meta or {})["audio"]["voiceover_words"]
            expected = [float(db.get(AudioItem, int(k)).start_time) + w[1] for k, ws in vw.items() for w in ws]
            for c in cues:
                assert min(abs(c["start"] - e) for e in expected) <= 0.1
        else:
            lead = 0.15
            expected = sorted(starts[i_sid] + lead for i_sid in starts
                              if any(ln["slot_id"] == i_sid and ln["text"] for ln in a["script"]["lines"]))
            for c in cues:
                assert min(abs(c["start"] - e - k * 0.4) for e in expected for k in range(3)) <= 0.1

        # UC08: licensed music with beat alignment
        r = client.post(f"/api/plans/{plan_id}/audio/tracks", headers=h,
                        json={"provider": "openverse", "external_id": "abc", "kind": "music"})
        assert r.status_code == 200, r.text
        af = db.get(AudioFile, r.json()["audio_file_id"])
        assert af.license == "by" and af.attribution_text and af.file_path.startswith("audio_library/")

        # R9: a file without a usable license record is never used
        bad = AudioFile(type="music", license="", file_path=af.file_path)
        db.add(bad)
        db.commit()
        with pytest.raises(Exception, match="license"):
            use_track(db, db.get(Plan, plan_id), bad, None)
        db.rollback()
        up = client.post("/api/audio-files", headers=h, data={"kind": "music", "license": "by-nc"},
                         files={"file": ("m.wav", music_src.read_bytes(), "audio/wav")})
        assert up.status_code == 422
        up = client.post("/api/audio-files", headers=h, data={"kind": "music", "license": "by"},
                         files={"file": ("m.wav", music_src.read_bytes(), "audio/wav")})
        assert up.status_code == 422 and "attribution" in up.json()["detail"]
        up = client.post("/api/audio-files", headers=h, data={"kind": "sfx", "license": "owned",
                                                              "rights_confirmed": "true"},
                         files={"file": ("s.wav", music_src.read_bytes(), "audio/wav")})
        assert up.status_code == 201

        # UC12: edit a voiceover line -> FEEDBACK edit_voiceover, words re-synthesised
        sid = next(ln["slot_id"] for ln in a["script"]["lines"] if ln["text"])
        e = client.patch(f"/api/plans/{plan_id}/audio/script", headers=h, json={"lines": {str(sid): "Grow 3x"}})
        assert e.status_code == 200, e.text
        # fact check (R9): a user-edited number the brief does not support is a warning, never a block
        assert [w["token"] for w in e.json()["script"]["fact_check"]] == ["3"]
        too_long = client.patch(f"/api/plans/{plan_id}/audio/script", headers=h,
                                json={"lines": {str(sid): " ".join(["word"] * 40)}})
        assert too_long.status_code == 422
        fb = client.get(f"/api/plans/{plan_id}/feedback", headers=h).json()
        assert any(f["type"] == "edit_voiceover" for f in fb)

        # approve + render: licensed audio mixed, subtitles burned, report lists licenses
        p = client.get(f"/api/plans/{plan_id}", headers=h).json()
        assert p["errors"] == 0, p["issues"]
        assert client.post(f"/api/plans/{plan_id}/approve", headers=h).status_code == 200
        from app.p5_render.service import render_plan
        c = render_plan(db, db.get(Plan, plan_id))
        rep = json.loads(storage.abspath(c.edit_report_path).read_text(encoding="utf-8"))
        assert rep["audio"]["mode"] == "ai" and rep["audio"]["subtitles"]["source"] == "voiceover"
        assert rep["settings_versions"]["audio"] == load_settings("audio").version  # R8: audio settings used
        assert [(w["rule"], w["token"]) for w in rep["warnings"] if w["rule"] == "fact_check"] == [("fact_check", "3")]
        assert {i["type"] for i in rep["audio"]["items"]} >= {"music", "voiceover"}
        assert all(i["license"] for i in rep["audio"]["items"])
        assert abs(rep["output"]["loudness"]["integrated_lufs"] + 14.0) <= 1.5
        assert rep["output"]["width"] == 1080 and rep["output"]["height"] == 1920
    finally:
        registry.set_override(None)


# ----------------------------------------------------------------------------- Fal music + Fal voiceover
def _music_prompt_responder(system, parts, schema):
    text = parts[-1].text
    names = re.findall(r"^- (\w+): [\d.]+–[\d.]+ s", text, re.M)
    return {"summary": "Bright fantasy adventure.", "global_styles": ["orchestral adventure", "light percussion"],
            "negative_styles": ["harsh distortion"],
            "sections": [{"name": n, "styles": ["rising strings"]} for n in names]}


def _pulses(path, seconds, bpm=120):
    """A click track (beats librosa can find) under a quiet pad."""
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    f"aevalsrc='0.8*sin(2*PI*880*t)*exp(-30*mod(t,{60 / bpm}))+0.05*sin(2*PI*110*t)':"
                    f"s=44100:d={seconds}", "-ac", "2", str(path)], check=True)


def test_fal_music_generation_voiceover_ducking_and_render(client, library, queued, db, monkeypatch,  # noqa: F811
                                                           tmp_path):
    from app.core import fal as falmod
    from app.core.fal import FakeFal
    from app.core.llm.registry import resolve_task
    from app.models import AudioFile, Plan
    from app.p4_planning.audio.service import build_ai_audio, generate_music
    from app.p4_planning.service import build_plan
    from app.p5_render.service import render_plan

    h, pid, brief_id, clips = library
    plan_state, audio_state = {"n": 0}, {"n": 0}
    fake = FakeProvider({"plan_selection": _responder(plan_state), "plan_concept": _concept,
                         "audio_plan": _audio_responder(audio_state), "music_prompt": _music_prompt_responder,
                         "music_analysis": [{"mood": "epic", "energy_shape": "rising", "has_vocals": "no",
                                             "intro": "medium", "ending": "sustained", "peak_section": "0",
                                             "rationale": "steady clicks"}]})
    registry.set_override(lambda task, fb: fake)
    _voiceover_on(db, brief_id)
    music_model = resolve_task("music_generation").chain[0]["model"]
    tts_model = resolve_task("tts").chain[0]["model"]
    music_wav, voice_wav = tmp_path / "gen.wav", tmp_path / "vo.wav"
    _pulses(music_wav, 20)
    _sine(voice_wav, 1.2, 330)

    def tts_result(args):
        words = args.get("text", args.get("prompt", "")).split()
        return {"audio": {"url": "https://fal.invalid/vo.wav", "content_type": "audio/wav", "file_name": "vo.wav"},
                "timestamps": [{"text": w, "start": round(i * 0.4, 3), "end": round(i * 0.4 + 0.35, 3)}
                               for i, w in enumerate(words)]}

    ff = FakeFal({music_model: {"audio_file": {"url": "https://fal.invalid/m.wav", "content_type": "audio/wav",
                                               "file_name": "m.wav"}},
                  tts_model: tts_result},
                 files={music_model: music_wav, tts_model: voice_wav})
    falmod.set_fal_override(ff)
    monkeypatch.setattr("app.p4_planning.audio.libraries.search_all",
                        lambda q, category="music", limit=None: {"query": q, "status": {}, "candidates": []})
    monkeypatch.setattr("app.api.audio_routes.enqueue", lambda *a, **k: None)
    try:
        plan_id = client.post(f"/api/briefs/{brief_id}/plans", headers=h, json={}).json()["plan_id"]
        build_plan(db, db.get(Plan, plan_id))
        out = build_ai_audio(db, db.get(Plan, plan_id))
        vo = out["voiceover"]
        assert vo["generated"] and vo["provider"] == "fal" and vo["timing_source"] == ["provider"]
        assert any(c["app_id"] == tts_model and "timestamps" in c["arguments"] for c in ff.calls)
        # the TTS request carries the script language code
        assert all(c["arguments"].get("language_code") == "en" for c in ff.calls if c["app_id"] == tts_model)

        # music: Claude-style description (fake) → code targets → Fal → analysis → edit
        res = generate_music(db, db.get(Plan, plan_id), None, None)
        af = db.get(AudioFile, res["audio_file_id"])
        assert af.license == "generated" and af.source.startswith(f"fal:{music_model}:") and af.bpm
        a = client.get(f"/api/plans/{plan_id}/audio", headers=h).json()
        gen, ed = a["music_generation"], a["music_edit"]
        assert gen["status"] == "done" and gen["prompt_trace"]["correction_rounds"] == 0
        assert gen["targets"]["duration"] == pytest.approx(gen["targets"]["total"] + 3.0, abs=1e-3)
        mcall = next(c for c in ff.calls if c["app_id"] == music_model)
        assert "Instrumental" in mcall["arguments"].get("prompt", "Instrumental") or "composition_plan" in \
            mcall["arguments"]
        assert ed["audio_file_id"] == af.audio_file_id and ed["analysis"]["decision"]["has_vocals"] == "no"
        assert ed["analysis"]["observation_status"] == "observed"
        lib = client.get("/api/audio-files?type=music", headers=h).json()
        assert any(x["audio_file_id"] == af.audio_file_id and x["origin"] == "generated" for x in lib)
        models = client.get("/api/audio/models", headers=h).json()
        assert models["fal_enabled"] and models["music"]["default"] == music_model

        # approve + render: the music plays as a prepared bed, ducked under the voice
        p = client.get(f"/api/plans/{plan_id}", headers=h).json()
        assert p["errors"] == 0, p["issues"]
        assert client.post(f"/api/plans/{plan_id}/approve", headers=h).status_code == 200
        c = render_plan(db, db.get(Plan, plan_id))
        rep = json.loads(storage.abspath(c.edit_report_path).read_text(encoding="utf-8"))
        mix = rep["audio"]["mix"]
        assert mix["speech_intervals"] and mix["music"][0]["bed"]["ducked"]
        # G4: with a generated voiceover the bed sits 7 dB under the voice (music_roles_voiced)
        assert mix["music"][0]["bed"]["bed_lufs"] == load_settings("audio").get("music_roles_voiced")["bed"][
            "bed_lufs"]
        assert mix["original_ducking"] in ("envelope", "static")
        assert {i["type"] for i in rep["audio"]["items"]} >= {"music", "voiceover"}
        assert abs(rep["output"]["loudness"]["integrated_lufs"] + 14.0) <= 1.5
    finally:
        registry.set_override(None)
        falmod.set_fal_override(None)
