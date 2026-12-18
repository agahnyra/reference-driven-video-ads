"""F5b music analysis for cutting.

Code measures (librosa): beats, downbeats, an energy curve and sections. Models (task ``music_analysis``: GLM and
Gemini through the router; Gemini hears the audio, GLM sees a code-made spectrogram and the measurements) answer
fixed-choice questions about the track. Code combines the answers and decides: a model answer is used only where the
models agree and it is consistent with the measurements, otherwise the measurement is used. Without any model the
analysis is code-only. The result is stored next to the audio file (``<file_path>.analysis.json``; AUDIO_FILE has no
analysis field in the ERD).
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.core import storage
from app.core.rules import load_instruction, load_settings

log = logging.getLogger(__name__)

TASK = "music_analysis"
CODE_VERSION = "music_analysis_code@1.5"  # 1.1: tempo octave toward the requested BPM, bounds snap to beats;
# 1.2: onset_sec, the first audible moment (leading silence of generated and library tracks);
# 1.3: beats over the whole track (librosa trim off: a quieter second half lost every beat, so the cuts there had
# no beat to land on); older sidecars get their beats refreshed on load;
# 1.4: beats tracked on a finer onset envelope (music_analysis.beat_hop): at hop 512 (23 ms) the beat line of
# generated tracks bowed by up to ±40 ms, close to the one-frame PQ-7 tolerance;
# 1.5: beat_strength per beat (onset strength at the beat, 0-1 against the track's own strong beats; accents for
# the render speed ramps)

MOODS = ["epic", "energetic", "playful", "uplifting", "calm", "tense", "dark", "emotional"]
SHAPES = ["rising", "arc", "wave", "flat", "falling"]
LEVELS = ["quiet", "medium", "loud"]
ENDINGS = ["fade_out", "sustained", "hard_stop"]


# ----------------------------------------------------------------------------- pure measurements
def downbeats_from_beats(beats: list[float], strengths: list[float], per_bar: int) -> list[float]:
    """The bar phase whose beats carry the most onset strength marks the downbeats (simple 4/4 assumption)."""
    if not beats:
        return []
    if len(beats) < per_bar:
        return [beats[0]]
    best = max(range(per_bar), key=lambda p: (sum(strengths[p::per_bar]) / max(1, len(strengths[p::per_bar])), -p))
    return [round(b, 3) for b in beats[best::per_bar]]


def beat_strengths(values: list[float], ref_pct: float) -> list[float]:
    """Onset strength at each beat, 0-1 against the track's own ``ref_pct`` percentile of the beat values (so one
    stray spike does not flatten the rest); 0 for a silent track."""
    if not values:
        return []
    ref = float(np.percentile(values, ref_pct))
    if ref <= 0:
        return [0.0] * len(values)
    return [round(min(1.0, max(0.0, v / ref)), 3) for v in values]


def leading_silence(rms: np.ndarray | list[float], hop_sec: float, rel_db: float) -> float:
    """Seconds before the track first gets within ``rel_db`` (negative) of its loudest RMS frame: the leading
    silence or near-silence that a bed must not start with (pure)."""
    r = np.asarray(rms, dtype=float)
    if r.size == 0 or float(r.max()) <= 0:
        return 0.0
    thr = float(r.max()) * 10 ** (rel_db / 20)
    idx = np.flatnonzero(r >= thr)
    return round(float(idx[0]) * hop_sec, 3) if idx.size else 0.0


def trailing_silence(rms: np.ndarray | list[float], hop_sec: float, rel_db: float) -> float | None:
    """The track's release: the end of its last RMS frame within ``rel_db`` (negative) of its loudest frame; after
    it the track is silent or near-silent (a generated track can end before its file does). None for
    an empty or silent signal (pure)."""
    r = np.asarray(rms, dtype=float)
    if r.size == 0 or float(r.max()) <= 0:
        return None
    idx = np.flatnonzero(r >= float(r.max()) * 10 ** (rel_db / 20))
    return round(float(idx[-1] + 1) * hop_sec, 3) if idx.size else None


def release_of(file_path_rel: str) -> float | None:
    """``measurements.release_sec`` of the track's sidecar; computed (and stored) for a sidecar made before it."""
    doc = load_analysis(file_path_rel)
    m = (doc or {}).get("measurements") or {}
    if m.get("release_sec") is not None:
        return float(m["release_sec"])
    import librosa

    cfg = load_settings("audio").get("music_analysis")
    y, sr = librosa.load(str(storage.abspath(file_path_rel)), sr=cfg["sample_rate"], mono=True,
                         duration=cfg["max_duration_sec"])
    hop = 512
    rel = trailing_silence(librosa.feature.rms(y=y, hop_length=hop)[0], hop / sr, cfg["release_rel_db"])
    if doc is not None and rel is not None:
        doc["measurements"] = {**m, "release_sec": rel}
        analysis_path(file_path_rel).write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return rel


def onset_of(file_path_rel: str) -> float:
    """``measurements.onset_sec`` of the track's sidecar; computed (and stored) for a sidecar made before 1.2."""
    doc = load_analysis(file_path_rel)
    m = (doc or {}).get("measurements") or {}
    if m.get("onset_sec") is not None:
        return float(m["onset_sec"])
    import librosa

    cfg = load_settings("audio").get("music_analysis")
    y, sr = librosa.load(str(storage.abspath(file_path_rel)), sr=cfg["sample_rate"], mono=True,
                         duration=cfg["max_duration_sec"])
    hop = 512
    onset = leading_silence(librosa.feature.rms(y=y, hop_length=hop)[0], hop / sr, cfg["onset_rel_db"])
    if doc is not None:
        doc["measurements"] = {**m, "onset_sec": onset}
        analysis_path(file_path_rel).write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return onset


def energy_windows(rms: np.ndarray, hop_sec: float, window_sec: float) -> list[float]:
    """Mean RMS per window, scaled to 0..1 (max = 1)."""
    per = max(1, int(round(window_sec / hop_sec)))
    n = int(np.ceil(len(rms) / per))
    vals = [float(np.mean(rms[i * per:(i + 1) * per])) for i in range(n)] if n else []
    top = max(vals, default=0.0)
    return [round(v / top, 4) if top > 0 else 0.0 for v in vals]


def section_stats(bounds: list[float], energy: list[float], window_sec: float) -> list[dict]:
    """Mean energy and level per section; ``bounds`` are section start times plus the track end."""
    out = []
    for i in range(len(bounds) - 1):
        a, b = bounds[i], bounds[i + 1]
        lo, hi = int(a / window_sec), max(int(a / window_sec) + 1, int(np.ceil(b / window_sec)))
        seg = energy[lo:hi] or [0.0]
        out.append({"index": i, "start": round(a, 3), "end": round(b, 3), "energy": round(float(np.mean(seg)), 4)})
    if out:
        es = sorted(s["energy"] for s in out)
        t1, t2 = es[len(es) // 3], es[(2 * len(es)) // 3]
        for s in out:
            s["level"] = "low" if s["energy"] < t1 else ("high" if s["energy"] >= t2 and s["energy"] > t1 else "mid")
    return out


def peak_candidates(sections: list[dict], k: int) -> list[int]:
    """Indices of the k most energetic sections (ties: the earlier one)."""
    return [s["index"] for s in sorted(sections, key=lambda s: (-s["energy"], s["index"]))[:k]]


def energy_shape(energy: list[float]) -> str:
    """Code's own answer to the 'energy shape' question, from the mean of the track's thirds."""
    if len(energy) < 3:
        return "flat"
    n = len(energy)
    a, b, c = (float(np.mean(energy[:n // 3])), float(np.mean(energy[n // 3: 2 * n // 3])),
               float(np.mean(energy[2 * n // 3:])))
    spread = max(a, b, c) - min(a, b, c)
    if spread < 0.12:
        return "flat"
    if a < b < c:
        return "rising"
    if a > b > c:
        return "falling"
    if b > a and b > c:
        return "arc"
    return "wave"


def intro_level(energy: list[float], window_sec: float, quiet_rel: float, seconds: float = 2.0) -> str:
    n = max(1, int(seconds / window_sec))
    head = float(np.mean(energy[:n])) if energy else 0.0
    return "quiet" if head < quiet_rel else ("loud" if head >= 0.75 else "medium")


def ending_type(energy: list[float], window_sec: float, seconds: float = 2.0) -> str:
    n = max(2, int(seconds / window_sec))
    tail = energy[-n:]
    if len(tail) < 2:
        return "hard_stop"
    if tail[-1] < 0.25 * max(tail[0], 1e-6) and tail[-1] < 0.2:
        return "fade_out"
    return "hard_stop" if tail[-1] >= 0.5 * max(tail) else "sustained"


class _UseHints(Exception):
    pass


@dataclass
class Measurements:
    duration: float
    tempo: float
    beats: list[float]
    downbeats: list[float]
    energy: list[float]
    window_sec: float
    sections: list[dict]
    peak_candidates: list[int]
    code_answers: dict = field(default_factory=dict)
    section_source: str = "clustered"  # clustered | requested (generated track with a composition plan)
    section_hints: list[float] | None = None
    tempo_hint: float | None = None  # the BPM the track was requested or listed with
    tempo_detected: float | None = None  # the beat tracker's own estimate before the octave choice
    onset_sec: float | None = None  # first audible moment (leading_silence), 1.2
    beat_strength: list[float] | None = None  # per beat, 0-1 (beat_strengths), 1.5

    def as_dict(self) -> dict:
        return {"duration": self.duration, "tempo": self.tempo, "beats": self.beats, "downbeats": self.downbeats,
                "energy": self.energy, "window_sec": self.window_sec, "sections": self.sections,
                "peak_candidates": self.peak_candidates, "code_answers": self.code_answers,
                "section_source": self.section_source, "section_hints": self.section_hints,
                "tempo_hint": self.tempo_hint, "tempo_detected": self.tempo_detected, "onset_sec": self.onset_sec,
                "beat_strength": self.beat_strength}


def fold_tempo(detected: float, hint: float | None, tol: float) -> float:
    """Beat trackers often lock onto double or half the tempo (e.g. 161.5 BPM detected for an 82.9 BPM request).
    Among the detected tempo, its double and its half, take the one nearest the hint (log ratio); another octave is
    taken only when it lies within ``tol`` (relative) of the hint, so a track that really has another tempo keeps
    it (e.g. 112.3 detected for 83 requested)."""
    if not hint or not detected or hint <= 0 or detected <= 0:
        return detected
    best = min((detected, detected * 2, detected / 2), key=lambda t: abs(math.log(t / hint)))
    return best if best == detected or abs(best / hint - 1) <= tol else detected


def snap_hints(hints: list[float], grid: list[float], duration: float, max_snap: float,
               min_len: float) -> list[float]:
    """Section bounds from requested section starts (a generated track's composition plan): each start snaps to the
    nearest beat of ``grid`` within ``max_snap`` seconds, else stays. A snap that would leave a section shorter
    than ``min_len`` (before it, or before the next requested start) keeps the requested time instead, so two
    snapped starts cannot squeeze out a requested section such as the peak; a requested start that is itself too
    close is dropped."""
    hs = sorted(hints)
    bounds = [0.0]
    for i, h in enumerate(hs):
        nxt = hs[i + 1] if i + 1 < len(hs) else duration
        near = min(grid, key=lambda d: abs(d - h)) if grid else h
        cands = [(near, True)] if near != h and abs(near - h) <= max_snap else []
        for t, snapped in [*cands, (h, False)]:
            if (t - bounds[-1] >= min_len and duration - t >= min_len
                    and (not snapped or nxt - t >= min_len)):
                bounds.append(round(t, 3))
                break
    return bounds + [duration]


def _beat_train(onset, sr: int, hop: int, tempo_hint: float | None, cfg: dict):
    """(tempo, detected tempo, beat strengths 0-1, beat times, downbeats) over the whole track. ``trim=False``: the
    default drops leading/trailing beats with weak onsets, which on a generated track with a softer second half
    can remove every beat of that half."""
    import librosa

    tempo, frames = librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=hop, trim=False)
    tempo = float(tempo if not hasattr(tempo, "__len__") else tempo[0])
    detected = tempo
    folded = fold_tempo(tempo, tempo_hint, cfg["tempo_octave_tolerance"])
    if folded != tempo:  # track the beats again at the chosen octave
        _, frames = librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=hop, bpm=folded, trim=False)
        tempo = folded
    beats = [round(float(t), 3) for t in librosa.frames_to_time(frames, sr=sr, hop_length=hop)]
    strengths = [float(onset[min(f, len(onset) - 1)]) for f in frames]
    return (tempo, detected, beat_strengths(strengths, cfg["strength_ref_pct"]), beats,
            downbeats_from_beats(beats, strengths, cfg["beats_per_bar"]))


def refresh_beats(file_path_rel: str, doc: dict) -> dict:
    """Bring a sidecar written by an older code version up to the current beat tracking (code only, librosa; the
    model observation, the decision and the sections are kept). Saved back with the new code version."""
    import librosa

    cfg = load_settings("audio").get("music_analysis")
    m = doc.get("measurements") or {}
    y, sr = librosa.load(str(storage.abspath(file_path_rel)), sr=cfg["sample_rate"], mono=True,
                         duration=cfg["max_duration_sec"])
    hop = cfg["beat_hop"]
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempo, detected, strength, beats, downbeats = _beat_train(onset, sr, hop, m.get("tempo_hint"), cfg)
    doc = {**doc, "code_version": CODE_VERSION,
           "measurements": {**m, "tempo": round(tempo, 1), "tempo_detected": round(detected, 1), "beats": beats,
                            "downbeats": downbeats, "beat_strength": strength},
           "beats_refreshed_from": doc.get("code_version")}
    analysis_path(file_path_rel).write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return doc


def measure(path: Path, section_hints: list[float] | None = None, tempo_hint: float | None = None) -> Measurements:
    import librosa

    cfg = load_settings("audio").get("music_analysis")
    sr = cfg["sample_rate"]
    y, sr = librosa.load(str(path), sr=sr, mono=True, duration=cfg["max_duration_sec"])
    duration = round(len(y) / sr, 3)
    hop = 512
    bh = cfg["beat_hop"]
    tempo, detected, strength, beats, downbeats = _beat_train(
        librosa.onset.onset_strength(y=y, sr=sr, hop_length=bh), sr, bh, tempo_hint, cfg)
    frames = librosa.time_to_frames(beats, sr=sr, hop_length=hop)  # sections stay on the hop-512 features
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    win = cfg["energy_window_sec"]
    energy = energy_windows(rms, hop / sr, win)
    # sections: agglomerative clustering of beat-synchronous chroma + MFCC, boundaries snapped to downbeats
    k = int(min(cfg["max_sections"], max(cfg["min_sections"], round(duration / cfg["section_target_sec"]))))
    bounds = [0.0]
    hints = [h for h in (section_hints or []) if 0 < h < duration]
    try:
        if hints:
            raise _UseHints
        feats = np.vstack([librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop),
                           librosa.feature.mfcc(y=y, sr=sr, hop_length=hop, n_mfcc=13)])
        sync = librosa.util.sync(feats, frames) if len(frames) > k else feats
        idx = librosa.segment.agglomerative(sync, k)
        # beat-synchronous column j starts at the j-th boundary of [0, beat frames..., end] (librosa.util.sync)
        cols = (librosa.util.fix_frames(frames, x_min=0, x_max=feats.shape[1]) if len(frames) > k
                else np.arange(feats.shape[1]))
        times = librosa.frames_to_time(cols, sr=sr, hop_length=hop)
        raw = sorted({round(float(times[min(i, len(times) - 1)]), 3) for i in idx if i > 0})
        for t in raw:
            snapped = min(downbeats, key=lambda d: abs(d - t)) if downbeats else t
            if snapped - bounds[-1] >= cfg["section_target_sec"] / 4 and duration - snapped >= 1.0:
                bounds.append(round(snapped, 3))
    except _UseHints:
        pass
    except Exception as e:  # noqa: BLE001  (very short or silent audio)
        log.info("section clustering skipped: %s", e)
    if hints:
        bounds = snap_hints(hints, beats, duration, cfg["hint_snap_sec"], cfg["section_target_sec"] / 4)
    else:
        bounds.append(duration)
    sections = section_stats(bounds, energy, win)
    peaks = peak_candidates(sections, cfg["peak_candidates"])
    code = {"energy_shape": energy_shape(energy), "intro": intro_level(energy, win, cfg["quiet_intro_rel"]),
            "ending": ending_type(energy, win), "peak_section": peaks[0] if peaks else 0}
    return Measurements(duration, round(tempo, 1), beats, downbeats, energy, win, sections, peaks, code,
                        "requested" if hints else "clustered", hints or None, tempo_hint,
                        round(detected, 1), leading_silence(rms, hop / sr, cfg["onset_rel_db"]), strength)


# ----------------------------------------------------------------------------- model observation
def observation_schema(n_sections: int) -> dict:
    return {
        "type": "object", "additionalProperties": False,
        "required": ["mood", "energy_shape", "has_vocals", "intro", "ending", "peak_section", "rationale"],
        "properties": {
            "mood": {"type": "string", "enum": MOODS},
            "energy_shape": {"type": "string", "enum": SHAPES},
            "has_vocals": {"type": "string", "enum": ["yes", "no"]},
            "intro": {"type": "string", "enum": LEVELS},
            "ending": {"type": "string", "enum": ENDINGS},
            "peak_section": {"type": "string", "enum": [str(i) for i in range(n_sections)]},
            "rationale": {"type": "string"},
        },
    }


def measurement_text(m: Measurements) -> str:
    lines = [f"Track length {m.duration:.1f} s, measured tempo {m.tempo:.0f} BPM.",
             "Sections measured by code (answer peak_section with one of these indices):"]
    for s in m.sections:
        lines.append(f"- section {s['index']}: {s['start']:.1f}–{s['end']:.1f} s")
    return "\n".join(lines)


def spectrogram_png(path: Path, dst: Path) -> Path:
    """Mel spectrogram as a greyscale PNG (time left → right) for models that cannot hear audio."""
    import librosa
    from PIL import Image

    cfg = load_settings("audio").get("music_analysis")
    w, h = cfg["spectrogram_px"]
    y, sr = librosa.load(str(path), sr=cfg["sample_rate"], mono=True, duration=cfg["max_duration_sec"])
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128), ref=np.max)
    img = ((mel - mel.min()) / max(1e-6, mel.max() - mel.min()) * 255).astype("uint8")[::-1]
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).resize((w, h)).save(dst)
    return dst


def combine(answers: dict[str, dict], m: Measurements, instrumental_known: bool = False) -> tuple[dict, dict]:
    """Deterministic decision per question. Agreement of all models → the model answer, but only when it is
    consistent with the measurement (peak among the code's top candidates); otherwise the code's own answer.
    ``mood`` has no code measurement: on disagreement it is 'mixed' and not used for decisions."""
    final: dict = {}
    detail: dict = {}
    for q in ["energy_shape", "intro", "ending", "peak_section", "has_vocals", "mood"]:
        votes = {p: str(a[q]) for p, a in answers.items() if q in a}
        agreed = votes and len(set(votes.values())) == 1
        value, how = None, ""
        if q == "peak_section":
            if agreed and int(next(iter(votes.values()))) in m.peak_candidates:
                value, how = int(next(iter(votes.values()))), "models_agree"
            else:
                value, how = m.code_answers["peak_section"], "code" if votes else "code_only"
        elif q == "has_vocals":
            if instrumental_known:
                value, how = "no", "generation_setting"
            elif agreed:
                value, how = next(iter(votes.values())), "models_agree"
            else:
                value, how = ("yes" if "yes" in votes.values() else "unknown"), ("conservative" if votes
                                                                                  else "code_only")
        elif q == "mood":
            value, how = (next(iter(votes.values())), "models_agree") if agreed else (
                "mixed" if votes else "unknown", "disagree" if votes else "code_only")
        else:
            value, how = (next(iter(votes.values())), "models_agree") if agreed else (
                m.code_answers[q], "code" if votes else "code_only")
        final[q] = value
        detail[q] = {"value": value, "how": how, "votes": votes, "code": m.code_answers.get(q)}
    disagreements = sum(1 for d in detail.values() if d["how"] in ("code", "conservative", "disagree"))
    return final, {"rule": "agree_or_code", "disagreements": disagreements, "questions": detail}


def observe(path: Path, m: Measurements, project_id: int | None = None) -> dict:
    """Ask the configured models (router: ensemble or single) and combine. Never raises: without any model the
    analysis is code-only and says so."""
    from app.core.llm.base import AudioPart, ImagePart, TextPart, supports_audio
    from app.core.llm.router import NoProviderAvailable, run_task

    try:
        instruction = load_instruction(TASK)
    except Exception as e:  # noqa: BLE001
        return {"status": f"code only: instruction missing ({e})", "answers": {}}
    schema = observation_schema(len(m.sections))
    rounds = load_settings("llm").get("max_correction_rounds")
    png = spectrogram_png(path, path.with_suffix(path.suffix + ".spectrogram.png"))
    text = measurement_text(m)

    def attempt(provider, cfg):
        from jsonschema import Draft202012Validator

        parts = [TextPart(text)]
        parts.append(AudioPart(path, "music track") if supports_audio(provider)
                     else ImagePart(png, "mel spectrogram, time left to right, low pitch at the bottom"))
        history: list[tuple[str, str]] = []
        for i in range(rounds + 1):
            res = provider.complete_json(system=instruction.text, parts=parts, schema=schema,
                                         max_tokens=cfg.get("max_tokens", 4000), task=TASK, history=history)
            errs = [e.message for e in Draft202012Validator(schema).iter_errors(res.data)]
            if not errs:
                return res
            if i == rounds:
                from app.core.llm.base import LLMError

                err = LLMError(f"invalid answer after {rounds} corrections: {errs[:3]}")
                err.kind = "invalid_output"
                raise err
            history.append((res.raw_text, "Fix these errors and return the complete JSON again:\n"
                            + "\n".join(f"- {e}" for e in errs)))
        raise AssertionError("unreachable")  # pragma: no cover

    def comb(results: dict) -> tuple[dict, dict]:
        return {p: r.data for p, r in results.items()}, {"disagreements": 0}

    try:
        out = run_task(TASK, attempt, comb, project_id)
    except NoProviderAvailable as e:
        return {"status": "code only: no model available", "answers": {},
                "attempts": [a.as_dict() for a in e.attempts]}
    except Exception as e:  # noqa: BLE001  (a routing/config problem must not block the edit)
        return {"status": f"code only: {type(e).__name__}: {str(e)[:200]}", "answers": {}}
    res = out.result
    answers = res if out.mode == "ensemble" and isinstance(res, dict) and all(
        isinstance(v, dict) for v in res.values()) else {out.provider: res.data}
    return {"status": "observed", "answers": answers, "trace": out.trace(), "instruction": instruction.tag}


# ----------------------------------------------------------------------------- stored result
def analysis_path(file_path_rel: str) -> Path:
    return storage.abspath(file_path_rel + ".analysis.json")


def load_analysis(file_path_rel: str) -> dict | None:
    """The stored analysis; a sidecar from before code 1.5 gets its beats refreshed first (``refresh_beats``)."""
    p = analysis_path(file_path_rel)
    if not p.exists():
        return None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if _older(doc.get("code_version"), "1.5") and storage.abspath(file_path_rel).exists():
        try:
            doc = refresh_beats(file_path_rel, doc)
        except Exception as e:  # noqa: BLE001 - an unreadable file keeps its stored analysis
            log.warning("beat refresh skipped for %s: %s", file_path_rel, e)
    return doc


def _older(code_version: str | None, than: str) -> bool:
    try:
        have = tuple(int(x) for x in str(code_version).split("@")[-1].split("."))
    except ValueError:
        return True
    return have < tuple(int(x) for x in than.split("."))


def analyze(file_path_rel: str, use_models: bool = True, instrumental_known: bool = False,
            project_id: int | None = None, section_hints: list[float] | None = None,
            tempo_hint: float | None = None) -> dict:
    """``section_hints``: requested section starts of a generated track; ``tempo_hint``: the BPM it was requested or
    listed with. Both are kept in the sidecar so a later re-analysis (model observation job) uses them again."""
    path = storage.abspath(file_path_rel)
    old = (load_analysis(file_path_rel) or {}).get("measurements") or {}
    if section_hints is None:
        section_hints = old.get("section_hints")
    if tempo_hint is None:
        tempo_hint = old.get("tempo_hint")
    m = measure(path, section_hints, tempo_hint)
    obs = observe(path, m, project_id) if use_models else {"status": "code only: models not requested",
                                                           "answers": {}}
    final, info = combine(obs.get("answers") or {}, m, instrumental_known)
    peak = m.sections[final["peak_section"]] if m.sections else None
    doc = {"code_version": CODE_VERSION, "settings_version": load_settings("audio").version,
           "measurements": m.as_dict(), "observation": obs, "decision": final, "combination": info,
           "peak": {"index": final["peak_section"], "start": peak["start"], "end": peak["end"]} if peak else None}
    p = analysis_path(file_path_rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return doc


def track_beats(path: Path) -> tuple[list[float], list[float], list[float]]:
    """(beats, downbeats, strengths) of any audio file with the current beat tracking (whole track, fine onset
    envelope), for a track without a sidecar (a user-chosen source track in the render)."""
    import librosa

    cfg = load_settings("audio").get("music_analysis")
    y, sr = librosa.load(str(path), sr=cfg["sample_rate"], mono=True, duration=cfg["max_duration_sec"])
    bh = cfg["beat_hop"]
    _, _, strength, beats, downbeats = _beat_train(librosa.onset.onset_strength(y=y, sr=sr, hop_length=bh), sr, bh,
                                                   None, cfg)
    return beats, downbeats, strength
