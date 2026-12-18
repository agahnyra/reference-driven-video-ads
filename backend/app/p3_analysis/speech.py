"""Speech awareness of candidate clips (pure functions; F3x-5 design).

The transcript has word timestamps for the whole media (faster-whisper, filtered like the subtitles, audio.json
transcript_filter). A clip edge inside a spoken sentence is moved to the nearest sentence boundary within
``snap_max_sec`` if the clip then still lies inside its window and keeps the clip duration rules; otherwise the edge
stays and the clip is marked ``cut_mid_sentence``. A clip whose words cover ``speech_share_min`` of it is a speech
clip (original sound for testimonial-style use).

Sentence boundary: after a word ending in . ! ? or at a pause of at least ``sentence_gap_sec`` between two words,
unless the word before the pause ends in a clause mark (, ; :), which is a pause inside the sentence (otherwise
"Build paths, | then escape." is split at a 0.36 s comma pause).
A cut point is the middle of the pause between two sentences; before the first and after the last word it lies
half a ``sentence_gap_sec`` outside the speech.

Speech the transcript did not hear (Whisper can return no words for a spoken line, so edges inside it would be
neither snapped nor flagged): the voice-activity regions of the transcription (``speech`` of the
transcript, Silero VAD, padding removed) that no word sentence covers for at least ``unheard_min_sec`` count as
sentences too, so an edge inside them is snapped to their boundary or flagged ``cut_mid_sentence``.
"""
from __future__ import annotations

ENDS = (".", "!", "?", "…")
CLAUSE = (",", ";", ":", "،", "、")


def filter_segments(segments: list[dict], flt: dict) -> list[dict]:
    """Whisper segments that pass the subtitle filter (no_speech_prob, avg_logprob, min_chars)."""
    out = []
    for s in segments:
        if s.get("no_speech_prob", 0.0) > flt["no_speech_prob_max"]:
            continue
        if s.get("avg_logprob", 0.0) < flt["avg_logprob_min"]:
            continue
        if len((s.get("text") or "").strip()) < flt["min_chars"]:
            continue
        out.append(s)
    return out


def words_of(segments: list[dict]) -> list[dict]:
    """Words of all segments in time order; each word carries its segment's detected language as ``lang``."""
    return sorted(({**w, "lang": s.get("language")} for s in segments for w in s.get("words", [])
                   if w["end"] > w["start"]), key=lambda w: w["start"])


def sentences(words: list[dict], gap: float) -> list[tuple[float, float]]:
    """Spoken sentences as (start, end) of word runs."""
    out: list[list[float]] = []
    for i, w in enumerate(words):
        prev = words[i - 1]["text"].rstrip() if i else ""
        boundary = prev.endswith(ENDS) or (w["start"] - words[i - 1]["end"] >= gap and not prev.endswith(CLAUSE)) \
            if i else True
        if out and not boundary:
            out[-1][1] = w["end"]
        else:
            out.append([w["start"], w["end"]])
    return [(a, b) for a, b in out]


def speech_spans(words: list[dict], gap: float, voiced: list | tuple = (), unheard_min: float = 0.0
                 ) -> list[tuple[float, float]]:
    """Word sentences plus the voiced regions (VAD) no word sentence covers, pieces of at least ``unheard_min``."""
    sents = sentences(words, gap)
    extra: list[tuple[float, float]] = []
    for a, b in voiced:
        cur = a
        for s, e in sents:
            if e <= cur or s >= b:
                continue
            if s > cur:
                extra.append((cur, s))
            cur = max(cur, e)
        if cur < b:
            extra.append((cur, b))
    return sorted(sents + [(a, b) for a, b in extra if b - a >= unheard_min - 1e-9])


def cut_points(sents: list[tuple[float, float]], gap: float) -> list[float]:
    if not sents:
        return []
    pts = [sents[0][0] - gap / 2]
    pts += [(a[1] + b[0]) / 2 for a, b in zip(sents, sents[1:], strict=False)]
    pts.append(sents[-1][1] + gap / 2)
    return pts


def inside_sentence(t: float, sents: list[tuple[float, float]]) -> bool:
    return any(a + 1e-6 < t < b - 1e-6 for a, b in sents)


def snap_clip(start: float, end: float, lo: float, hi: float, words: list[dict], cfg: dict,
              dur: dict, voiced: list | tuple = ()) -> tuple[float, float, dict]:
    """(start, end, info). ``lo``/``hi``: the window the clip must stay in; ``dur``: clip_rules.json duration;
    ``voiced``: voice-activity regions of the transcript (speech the transcript may not have heard)."""
    sents = speech_spans(words, cfg["sentence_gap_sec"], voiced, cfg["unheard_min_sec"])
    pts = cut_points(sents, cfg["sentence_gap_sec"])
    info: dict = {"snapped": [], "cut_mid_sentence": {"start": False, "end": False}}

    def ok(a: float, b: float) -> bool:
        return lo - 1e-6 <= a < b <= hi + 1e-6 and dur["min_sec"] - 1e-6 <= b - a <= dur["max_sec"] + 1e-6

    for edge in ("start", "end"):
        t = start if edge == "start" else end
        if not inside_sentence(t, sents):
            continue
        cands = sorted((p for p in pts if abs(p - t) <= cfg["snap_max_sec"] + 1e-9), key=lambda p: abs(p - t))
        moved = False
        for p in cands:
            a, b = (round(p, 3), end) if edge == "start" else (start, round(p, 3))
            if ok(a, b):
                info["snapped"].append(f"{edge} {t:.2f} -> {p:.2f} (sentence boundary)")
                start, end = a, b
                moved = True
                break
        if not moved:
            info["cut_mid_sentence"][edge] = True
    return start, end, info


def speech_meta(start: float, end: float, words: list[dict], cfg: dict) -> dict:
    """``sentences``: the spoken sentences inside the clip, times in seconds from the clip start (like overlay
    spans), clamped to the clip; each with its ``text``, ``lang`` (the language detected for most of its words) and
    ``words`` [[text, start, end]] in clip seconds."""
    inside = [w for w in words if w["end"] > start and w["start"] < end]
    covered = sum(min(w["end"], end) - max(w["start"], start) for w in inside)
    share = covered / max(end - start, 1e-6)
    sents = []
    for a, b in sentences(inside, cfg["sentence_gap_sec"]):
        ws = [w for w in inside if a - 1e-6 <= w["start"] and w["end"] <= b + 1e-6]
        langs = [w.get("lang") for w in ws if w.get("lang")]
        sents.append({"start": round(max(a, start) - start, 3), "end": round(min(b, end) - start, 3),
                      "text": " ".join(w["text"] for w in ws),
                      "lang": max(set(langs), key=langs.count) if langs else None,
                      "words": [[w["text"], round(max(w["start"], start) - start, 3),
                                 round(min(w["end"], end) - start, 3)] for w in ws]})
    return {"has_speech": share >= cfg["speech_share_min"], "speech_share": round(share, 3), "words": len(inside),
            "text": " ".join(w["text"] for w in inside)[:500], "sentences": sents}
