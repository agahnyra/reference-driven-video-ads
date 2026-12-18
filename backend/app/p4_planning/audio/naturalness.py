"""Naturalness standard: audio-side measures, so the voiceover never sounds robotic.

Pure measures on the voiceover as placed. The gates (pass/fail thresholds) live in config (audio.json
``naturalness``) and render QA reads the stored report. The model never scores: every number here is computed
from word timings or the audio signal."""

from __future__ import annotations

import math

VOWELS = set("aeıioöuüâîûAEIİOÖUÜÂÎÛ")


def syllables(text: str, lang: str = "tr") -> int:
    """Turkish (and the default): one syllable per vowel. Other languages: vowel groups (a fair proxy)."""
    if (lang or "tr")[:2] == "tr":
        return sum(ch in VOWELS for ch in text)
    n, prev = 0, False
    for ch in text.lower():
        v = ch in "aeiouyàáâäèéêëìíîïòóôöùúûü"
        n += v and not prev
        prev = v
    return n


def speech_measures(words: list[tuple[str, float, float]], lang: str = "tr") -> dict:
    """N-1 / N-2 on the output timeline: ``words`` = [(text, start, end)] of the voiceover. Returns the first
    and last word, the longest gap between consecutive words, and syllables per second over the spoken stretch
    (first word start to last word end, pauses included, as a listener hears the pace)."""
    ws = sorted((w for w in words if w[2] > w[1]), key=lambda w: w[1])
    if not ws:
        return {"words": 0}
    gaps = [round(b[1] - a[2], 3) for a, b in zip(ws, ws[1:], strict=False)]
    span = ws[-1][2] - ws[0][1]
    syl = sum(syllables(w[0], lang) for w in ws)
    return {"words": len(ws), "speech_start": round(float(ws[0][1]), 3), "speech_end": round(float(ws[-1][2]), 3),
            "max_word_gap_sec": float(max(gaps, default=0.0)), "syllables": syl,
            "syllables_per_sec": round(float(syl / span), 2) if span > 0 else None}


def share_before(words: list[tuple[str, float, float]], t: float) -> float | None:
    """N-1: the share of the spoken time (word durations) that ends before ``t`` (the end card start)."""
    tot = sum(max(0.0, e - s) for _, s, e in words)
    if tot <= 0:
        return None
    return round(sum(max(0.0, min(e, t) - s) for _, s, e in words if s < t) / tot, 3)


def f0_spread(path: str, fmin: float = 60.0, fmax: float = 400.0, clip_st: float = 9.0) -> dict:
    """N-5: pitch movement over the whole read, in semitones around its median (pyin). Frames further than
    ``clip_st`` from the median are tracker octave errors (typically 1-5 per take) and are left out."""
    import librosa
    import numpy as np

    y, sr = librosa.load(path, sr=22050)
    f0, voiced, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, frame_length=1024)
    v = f0[voiced & ~np.isnan(f0)]
    if len(v) < 10:
        return {"f0_std_st": None}
    st = 12 * np.log2(v / np.median(v))
    keep = st[np.abs(st) < clip_st]
    return {"f0_std_st": round(float(np.std(keep)), 2), "f0_median_hz": round(float(np.median(v)), 1),
            "f0_octave_errors": int(len(st) - len(keep))}


def sentence_spans(words: list[tuple[str, float, float]]) -> list[tuple[float, float]]:
    """(start, end) of each sentence: words up to one ending in . ! ? or an ellipsis."""
    out, a = [], None
    for text, s, e in sorted(words, key=lambda w: w[1]):
        a = s if a is None else a
        if text.rstrip("\"'»)”’").endswith((".", "!", "?", "…")):
            out.append((a, e))
            a = None
    if a is not None and words:
        out.append((a, max(w[2] for w in words)))
    return out


def sentence_variation(path: str, words: list[tuple[str, float, float]], offset: float = 0.0, fmin: float = 60.0,
                       fmax: float = 400.0, clip_st: float = 9.0, min_frames: int = 10) -> dict:
    """N-5: pitch and energy per sentence and between sentences. A whole-read spread alone can look healthy on a
    read that sounds monotone. Per sentence: its pitch range (10th to 90th percentile,
    semitones around the read's median) and its median pitch and energy (dB, frames within 40 dB of the
    sentence's loudest). Between sentences: the standard deviation of the sentence medians (do the sentences
    sound alike?). ``words`` on the file's own timeline after subtracting ``offset``. Octave errors (beyond
    ``clip_st``) are left out."""
    import librosa
    import numpy as np

    sr, hop = 22050, 256
    y, _ = librosa.load(path, sr=sr)
    f0, voiced, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, frame_length=1024, hop_length=hop)
    t = np.arange(len(f0)) * hop / sr
    ok = voiced & ~np.isnan(f0)
    if ok.sum() < min_frames:
        return {"sentences_measured": 0}
    med = float(np.median(f0[ok]))
    st = np.full(len(f0), np.nan)
    st[ok] = 12 * np.log2(f0[ok] / med)
    ok &= np.abs(np.nan_to_num(st, nan=99.0)) < clip_st
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0][: len(t)]
    rdb = 20 * np.log10(rms + 1e-9)
    rows = []
    for a, b in sentence_spans([(w, s - offset, e - offset) for w, s, e in words]):
        m = (t >= a) & (t <= b)
        v = st[m & ok]
        if v.size < min_frames:
            continue
        e = rdb[m]
        rows.append({"start": round(a + offset, 3), "end": round(b + offset, 3),
                     "pitch_med_st": round(float(np.median(v)), 2),
                     "pitch_range_st": round(float(np.percentile(v, 90) - np.percentile(v, 10)), 2),
                     "energy_db": round(float(np.median(e[e > e.max() - 40])), 2)})
    out: dict = {"sentences_measured": len(rows), "sentences": rows}
    if rows:
        out["sentence_pitch_range_st"] = round(float(np.median([r["pitch_range_st"] for r in rows])), 2)
    if len(rows) > 1:
        out["between_pitch_std_st"] = round(float(np.std([r["pitch_med_st"] for r in rows])), 2)
        out["between_energy_std_db"] = round(float(np.std([r["energy_db"] for r in rows])), 2)
    return out


def momentary_track(path: str) -> tuple[list[float], list[float]]:
    """EBU R128 momentary loudness (LUFS, 400 ms, K-weighted) every 100 ms of a file (ffmpeg ebur128):
    (window end times, loudness)."""
    import re
    import subprocess

    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-af", "ebur128=framelog=info", "-f",
                        "null", "-"], capture_output=True, text=True)
    rows = re.findall(r"t:\s*([0-9.]+)\s+TARGET.*?M:\s*(-?[0-9.]+)", p.stderr)
    return [float(a) for a, _ in rows], [float(b) for _, b in rows]


def junction_steps(path: str, words: list[tuple[str, float, float]], window: float = 0.4) -> dict:
    """Pitch and loudness steps at every sentence junction; reported data only, with no threshold.

    On test takes the steps did not separate a take heard as disjointed fragments from the takes that passed. The
    loudness step (LU) compares the loudest EBU R128 momentary value over the last ``2 x window`` seconds of the
    sentence against the first ``2 x window`` of the next, so the level of speech is compared, not a pause (a word
    end that included the pause would read as a 27 LU step). The pitch step (semitones) compares the medians of the
    last and first ``window`` seconds."""
    import librosa
    import numpy as np

    spans = sentence_spans(words)
    if len(spans) < 2:
        return {"junctions": []}
    ts, ms = (np.array(x) for x in momentary_track(path))
    sr, hop = 22050, 256
    y, _ = librosa.load(path, sr=sr)
    f0, voiced, _ = librosa.pyin(y, fmin=60.0, fmax=400.0, sr=sr, frame_length=1024, hop_length=hop)
    tt = np.arange(len(f0)) * hop / sr
    ok = voiced & ~np.isnan(f0)
    med = float(np.median(f0[ok])) if ok.any() else 1.0

    def loud(a: float, b: float) -> float | None:  # momentary at t covers t - 0.4 .. t
        x = ms[(ts >= a + 0.4 - 1e-6) & (ts <= b + 1e-6)] if len(ts) else []
        return float(np.max(x)) if len(x) else None

    def pitch(a: float, b: float) -> float | None:
        x = 12 * np.log2(f0[(tt >= a) & (tt <= b) & ok] / med)
        x = x[np.abs(x) < 9]
        return float(np.median(x)) if x.size > 3 else None

    rows = []
    for (_, a1), (b0, b1) in zip(spans, spans[1:], strict=False):
        le, ls = loud(max(spans[0][0], a1 - 2 * window), a1), loud(b0, min(b0 + 2 * window, b1))
        pe, ps = pitch(a1 - window, a1), pitch(b0, b0 + window)
        rows.append({"t": round(float(a1), 3),
                     "loudness_step_lu": None if le is None or ls is None else round(ls - le, 1),
                     "pitch_step_st": None if pe is None or ps is None else round(ps - pe, 1)})
    lu = [abs(r["loudness_step_lu"]) for r in rows if r["loudness_step_lu"] is not None]
    st = [abs(r["pitch_step_st"]) for r in rows if r["pitch_step_st"] is not None]
    return {"junctions": rows, "junction_loudness_step_max_lu": max(lu) if lu else None,
            "junction_pitch_step_max_st": max(st) if st else None}


def levels_db(path: str, frame_sec: float, hop_sec: float, sr: int = 8000) -> tuple[list[float], list[float]]:
    """Short-term level (dBFS, RMS over ``frame_sec`` every ``hop_sec``, mono at ``sr``) of an audio file:
    (frame centre times, levels)."""
    import subprocess

    import numpy as np

    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float64) / 32768.0
    n, h = max(1, int(round(frame_sec * sr))), max(1, int(round(hop_sec * sr)))
    ts, lv = [], []
    for i in range(0, max(0, len(x) - n + 1), h):
        p = float((x[i:i + n] ** 2).mean())
        ts.append(round((i + n / 2) / sr, 3))
        lv.append(round(10 * math.log10(max(p, 1e-12)), 2))
    return ts, lv


def speech_spread(times: list[float], levels: list[float], intervals: list[tuple[float, float]], frame_sec: float,
                  skip: list[tuple[float, float]] | None = None, lo_pct: float = 5, hi_pct: float = 95,
                  floor_db: float = -60.0) -> dict:
    """N-6 (pure): how much the music level moves while the voice speaks. Per speech interval, the spread
    (``hi_pct`` minus ``lo_pct`` percentile, dB) of the frames that lie wholly inside it and outside ``skip``
    (the drop-out); intervals with fewer than 3 such frames are not measured, silent frames (under ``floor_db``)
    neither. Each interval separately: the ducking depth is constant inside one (the climax zone is its own
    interval), so the spread is the music's own movement under the voice. Returns the largest spread and its
    interval."""
    def pct(xs, q):
        xs = sorted(xs)
        k = (len(xs) - 1) * q / 100
        f = math.floor(k)
        return xs[f] + (xs[min(f + 1, len(xs) - 1)] - xs[f]) * (k - f)

    half = frame_sec / 2
    worst = {"music_speech_spread_db": None, "interval": None, "intervals_measured": 0}
    for a, b in intervals:
        xs = [v for t, v in zip(times, levels, strict=True)
              if a <= t - half and t + half <= b and v > floor_db
              and not any(s - half < t < e + half for s, e in (skip or []))]
        if len(xs) < 3:
            continue
        worst["intervals_measured"] += 1
        sp = round(pct(xs, hi_pct) - pct(xs, lo_pct), 2)
        if worst["music_speech_spread_db"] is None or sp > worst["music_speech_spread_db"]:
            worst.update(music_speech_spread_db=sp, interval=[round(a, 3), round(b, 3)])
    return worst


def limits_for(limits: dict, lang: str | None) -> dict:
    """The limits for one language (N-2 was first calibrated on Turkish only). A limit
    may carry ``by_lang`` {code: {"min"?, "max"?}}; the language's entry (two-letter code) overrides that limit's own
    min / max, which stay the default for any language without an entry. The resolved limit carries ``lang`` when a
    language entry was used. Pure; ``gate`` rows then carry the min / max they were judged against."""
    code = (lang or "")[:2]
    out = {}
    for key, lim in limits.items():
        by = lim.get("by_lang") or {}
        out[key] = {**{k: v for k, v in lim.items() if k != "by_lang"}, **(by.get(code) or {}),
                    **({"lang": code} if code in by else {})}
    return out


def gate(measures: dict, limits: dict) -> list[dict]:
    """Checks every measured value against ``limits`` ({key: {"min"?, "max"?, "gate", "report_only"?}}). A value
    that is not measured is not failed here (render QA decides on missing measures); a ``report_only`` measure is
    stored with its gate and always passes (e.g. an N-5 measure that does not separate reads heard as monotone).
    Returns one row per check."""
    rows = []
    for key, lim in limits.items():
        v = measures.get(key)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        ok = (lim.get("min") is None or v >= lim["min"] - 1e-9) and (lim.get("max") is None or v <= lim["max"] + 1e-9)
        row = {"gate": lim.get("gate"), "measure": key, "value": v, "min": lim.get("min"), "max": lim.get("max"),
               "pass": bool(ok) or bool(lim.get("report_only")), **({"lang": lim["lang"]} if lim.get("lang") else {})}
        if lim.get("report_only"):
            row["report_only"] = True
        rows.append(row)
    return rows
