"""Code-side detectors of DFD 2.0: shots (PySceneDetect), transcript (faster-whisper), beats (librosa).

Heavy libraries are imported inside the functions so the API process stays light.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path


def detect_shots(path: Path, cfg: dict, duration: float) -> list[tuple[float, float]]:
    """Shot list of the proxy. ``cfg['detector']``: "content" (PySceneDetect ContentDetector) or "content+adaptive"
    (the union of the cuts of ContentDetector and AdaptiveDetector, which also finds fades, dissolves and
    pop-in transitions that change the content without one large frame-to-frame jump)."""
    from scenedetect import AdaptiveDetector, ContentDetector, SceneManager, open_video

    sm = SceneManager()
    sm.add_detector(ContentDetector(threshold=cfg["threshold"], min_scene_len=1))
    if cfg.get("detector") == "content+adaptive":
        a = cfg["adaptive"]
        sm.add_detector(AdaptiveDetector(adaptive_threshold=a["adaptive_threshold"], window_width=a["window_width"],
                                         min_content_val=a["min_content_val"], min_scene_len=1))
    sm.detect_scenes(open_video(str(path)), show_progress=False)
    shots = [(round(s.get_seconds(), 3), round(e.get_seconds(), 3)) for s, e in sm.get_scene_list()]
    if not shots:
        shots = [(0.0, round(duration, 3))]
    return merge_short_shots(shots, cfg["min_scene_len_sec"])


def merge_short_shots(shots: list[tuple[float, float]], min_len: float) -> list[tuple[float, float]]:
    """Shots shorter than min_len (detector flicker) are merged into the previous shot."""
    out: list[list[float]] = []
    for s, e in shots:
        if out and e - s < min_len:
            out[-1][1] = e
        else:
            out.append([s, e])
    if len(out) > 1 and out[0][1] - out[0][0] < min_len:
        out[1][0] = out[0][0]
        out.pop(0)
    return [(a, b) for a, b in out]


@lru_cache(maxsize=2)
def _whisper(model: str, compute_type: str):
    from faster_whisper import WhisperModel

    return WhisperModel(model, device="cpu", compute_type=compute_type)


def transcribe(wav: Path, cfg: dict) -> dict:
    import librosa

    model = _whisper(cfg["model"], cfg["compute_type"])
    # decode with librosa (16 kHz mono float32) instead of PyAV, whose newer releases broke
    # faster-whisper's own decoder
    audio, _ = librosa.load(str(wav), sr=16000, mono=True)
    segments, info = model.transcribe(audio, beam_size=cfg["beam_size"], vad_filter=True)
    return {"language": info.language,
            "segments": [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
                         for s in segments]}


def transcribe_words(wav: Path, cfg: dict) -> list[dict]:
    """Segments with word timestamps and the speech probabilities used by the subtitle filter."""
    import librosa

    model = _whisper(cfg["model"], cfg["compute_type"])
    audio, _ = librosa.load(str(wav), sr=16000, mono=True)
    segments, _ = model.transcribe(audio, beam_size=cfg["beam_size"], vad_filter=True, word_timestamps=True)
    return [{"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip(),
             "no_speech_prob": s.no_speech_prob, "avg_logprob": s.avg_logprob,
             "words": [{"text": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3)}
                       for w in (s.words or []) if w.word.strip()]}
            for s in segments]


def speech_chunks(audio, sr: int, cfg: dict) -> list[tuple[float, float]]:
    """Speech regions (seconds) by the Silero VAD bundled with faster-whisper, merged across short pauses."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    ts = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=int(cfg["vad_min_silence_sec"] * 1000),
                                                 speech_pad_ms=int(cfg["pad_sec"] * 1000)), sampling_rate=sr)
    out: list[list[float]] = []
    for t in ts:
        a, b = t["start"] / sr, t["end"] / sr
        if out and a - out[-1][1] < cfg["merge_gap_sec"] and b - out[-1][0] <= cfg["max_chunk_sec"]:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def transcribe_footage(wav: Path, cfg: dict, flt: dict) -> dict:
    """Transcribe the whole media with word timestamps, one Whisper call per speech chunk.

    The language is detected per chunk because a mixed video joins lines in several languages; one language per
    file missed 4 of 10 lines on a mixed-language test video. Segments that fail the subtitle filter (audio.json
    transcript_filter) are dropped from ``segments`` and counted in ``filtered``."""
    import collections

    import librosa

    from app.p3_analysis.speech import filter_segments

    sr = 16000
    model = _whisper(cfg["model"], cfg["compute_type"])
    audio, _ = librosa.load(str(wav), sr=sr, mono=True)
    raw, langs = [], collections.Counter()
    chunks = speech_chunks(audio, sr, cfg["chunks"])
    pad = cfg["chunks"]["pad_sec"]
    for a, b in chunks:
        segments, info = model.transcribe(audio[int(a * sr):int(b * sr)], beam_size=cfg["beam_size"],
                                          vad_filter=False, word_timestamps=True,
                                          condition_on_previous_text=False)
        for s in segments:
            seg = {"start": round(a + s.start, 3), "end": round(a + s.end, 3), "text": s.text.strip(),
                   "language": info.language, "no_speech_prob": round(s.no_speech_prob, 4),
                   "avg_logprob": round(s.avg_logprob, 4),
                   "words": [{"text": w.word.strip(), "start": round(a + w.start, 3), "end": round(a + w.end, 3)}
                             for w in (s.words or []) if w.word.strip()]}
            raw.append(seg)
            langs[info.language] += s.end - s.start
    kept = filter_segments(raw, flt)
    return {"language": langs.most_common(1)[0][0] if langs else None, "languages": dict(langs),
            "segments": kept, "filtered": len(raw) - len(kept), "words": True, "chunked": True,
            # voice activity without the VAD padding: speech the transcript may not have heard (speech.py)
            "speech": [[round(a + pad, 3), round(b - pad, 3)] for a, b in chunks if b - a > 2 * pad]}


def detect_beats(wav: Path, cfg: dict) -> list[float]:
    import librosa

    y, sr = librosa.load(str(wav), sr=cfg["sample_rate"], mono=True)
    if y.size == 0:
        return []
    _, frames = librosa.beat.beat_track(y=y, sr=sr)
    return [round(float(t), 3) for t in librosa.frames_to_time(frames, sr=sr)]


def keyframe_times(start: float, end: float, cfg: dict) -> list[float]:
    """1-3 keyframes per shot, evenly spaced (one per cfg['sec_per_keyframe'] seconds)."""
    dur = max(0.0, end - start)
    n = int(min(cfg["max_per_shot"], max(cfg["min_per_shot"], -(-dur // cfg["sec_per_keyframe"]))))
    return [round(start + dur * (i + 0.5) / n, 3) for i in range(n)]
