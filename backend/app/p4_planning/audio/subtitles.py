"""C1 automatic subtitles (pure): words with output-timeline timestamps → cues → SRT / ASS.

Word timings come from the TTS alignment (voiceover) or from faster-whisper word timestamps of the rendered
original sound; cues never move a word, so the subtitle timing equals the audio timing (±100 ms check).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str  # may contain "\n"

    def as_dict(self) -> dict:
        return asdict(self)


def words_from_alignment(chars: list[str], starts: list[float], ends: list[float], offset: float = 0.0) -> list[Word]:
    """ElevenLabs character alignment → words (whitespace-separated), shifted by ``offset`` seconds."""
    words: list[Word] = []
    buf, ws, we = "", None, None
    for ch, s, e in zip(chars, starts, ends, strict=True):
        if ch.isspace():
            if buf:
                words.append(Word(buf, round(ws + offset, 3), round(we + offset, 3)))
            buf, ws, we = "", None, None
            continue
        if not buf:
            ws = s
        buf += ch
        we = e
    if buf:
        words.append(Word(buf, round(ws + offset, 3), round(we + offset, 3)))
    return words


SENTENCE_END = ".!?…"
CLAUSE_END = ",;:–—"
_CLOSERS = "\"'»)”’"


def _ends_with(w: Word, marks: str) -> bool:
    return w.text.rstrip(_CLOSERS).endswith(tuple(marks))


def _text(ws: list[Word]) -> str:
    return " ".join(w.text for w in ws)


def split_lines(ws: list[Word], max_chars: int, max_lines: int, min_words: int) -> list[str]:
    """Lines of one cue. One line if it fits; else the two-line break that keeps both lines within max_chars,
    avoids a line of fewer than min_words words (an orphan), prefers a clause end and balances the lengths."""
    if len(_text(ws)) <= max_chars or len(ws) < 2:
        return [_text(ws)]
    if max_lines >= 2:
        best = None
        for k in range(1, len(ws)):
            a, b = _text(ws[:k]), _text(ws[k:])
            if len(a) > max_chars or len(b) > max_chars:
                continue
            score = (int(min(k, len(ws) - k) < min_words), 0 if _ends_with(ws[k - 1], SENTENCE_END + CLAUSE_END) else 1,
                     abs(len(a) - len(b)))
            if best is None or score < best[0]:
                best = (score, [a, b])
        if best is not None:
            return best[1]
    lines, line = [], ""  # longer than two lines: greedy wrap (the cue splitter avoids this)
    for w in ws:
        cand = f"{line} {w.text}".strip()
        if len(cand) > max_chars and line:
            lines.append(line)
            line = w.text
        else:
            line = cand
    return [*lines, line]


def _fits(ws: list[Word], max_chars: int, max_lines: int, max_cue_sec: float, min_words: int) -> bool:
    return (ws[-1].end - ws[0].start <= max_cue_sec
            and len(split_lines(ws, max_chars, max_lines, min_words)) <= max_lines)


def _split(ws: list[Word], max_chars: int, max_lines: int, max_cue_sec: float, min_words: int) -> list[list[Word]]:
    """A run of words → cues. A run that does not fit is cut where a cue ends a sentence or clause, neither side
    is a short fragment (fewer than min_words words) and the sides are balanced; each side is cut again if needed."""
    if len(ws) < 2 or _fits(ws, max_chars, max_lines, max_cue_sec, min_words):
        return [ws]
    best = None
    for k in range(1, len(ws)):
        left, right = ws[:k], ws[k:]
        mark = 0 if _ends_with(left[-1], SENTENCE_END) else 1 if _ends_with(left[-1], CLAUSE_END) else 2
        score = (int(min(len(left), len(right)) < min_words), mark, abs(len(_text(left)) - len(_text(right))))
        if best is None or score < best[0]:
            best = (score, k)
    k = best[1]
    return (_split(ws[:k], max_chars, max_lines, max_cue_sec, min_words)
            + _split(ws[k:], max_chars, max_lines, max_cue_sec, min_words))


def build_cues(words: list[Word], max_chars: int, max_lines: int, max_cue_sec: float, min_cue_sec: float,
               gap_break_sec: float = 0.6, min_words_per_line: int = 3) -> list[Cue]:
    """Words → cues. A pause ≥ gap_break_sec and a sentence end always end a cue (one sentence per cue when it
    fits); a sentence that does not fit (max_lines × max_chars, max_cue_sec) is cut at a clause end, never leaving a
    fragment of fewer than min_words_per_line words. Lines are balanced the same way (F5c design §8.3). Cues never
    move a word: the timing equals the audio timing (C1)."""
    runs: list[list[Word]] = []
    for w in words:
        prev = runs[-1][-1] if runs and runs[-1] else None
        if prev and (w.start - prev.end >= gap_break_sec or _ends_with(prev, SENTENCE_END)):
            runs.append([])
        if not runs:
            runs.append([])
        runs[-1].append(w)
    cues: list[Cue] = []
    for run in runs:
        for ws in _split(run, max_chars, max_lines, max_cue_sec, min_words_per_line):
            start, end = ws[0].start, ws[-1].end
            if end - start < min_cue_sec:
                end = start + min_cue_sec
            lines = split_lines(ws, max_chars, max_lines, min_words_per_line)
            cues.append(Cue(round(start, 3), round(end, 3), "\n".join(lines[:max_lines])))
    # no overlaps after the minimum-duration extension
    fixed: list[Cue] = []
    for i, c in enumerate(cues):
        end = c.end
        if i + 1 < len(cues) and end > cues[i + 1].start:
            end = cues[i + 1].start
        fixed.append(Cue(c.start, round(end, 3), c.text))
    return fixed


def burn_cues(words: list[Word], hide: list[tuple[float, float]], until: float | None, max_chars: int,
              max_lines: int, max_cue_sec: float, min_cue_sec: float, min_words_per_line: int = 3
              ) -> tuple[list[Cue], dict]:
    """Burned voiceover captions: no caption while a headline is on screen (`hide`:
    the headline windows) and none from the end-card start (`until`). A word is hidden when its midpoint is; a cue
    never runs into a hidden window. Returns the cues and counts for the edit report."""
    def hidden(t: float) -> str | None:
        if until is not None and t >= until:
            return "end_card"
        return "headline" if any(a <= t < b for a, b in hide) else None

    keep, dropped = [], {"headline": 0, "end_card": 0}
    for w in words:
        why = hidden((w.start + w.end) / 2)
        if why:
            dropped[why] += 1
        else:
            keep.append(w)
    edges = sorted([a for a, _ in hide] + ([until] if until is not None else []))
    cues = []
    delayed = 0
    for c in build_cues(keep, max_chars, max_lines, max_cue_sec, min_cue_sec, min_words_per_line=min_words_per_line):
        start = c.start
        while (inside := next((b for a, b in hide if a <= start < b), None)) is not None:
            start = inside  # a cue never starts under a drawn text layer (e.g. a held headline's tail)
        stop = next((e for e in edges if e > start), None)
        end = round(min(c.end, stop), 3) if stop is not None else c.end
        if end - start <= 0:
            continue
        delayed += start > c.start
        cues.append(Cue(round(start, 3), end, c.text))
    return cues, {"burned": len(cues), "words": len(keep), "hidden_words": dropped, "delayed_starts": delayed}


def _ts_srt(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(cues: list[Cue]) -> str:
    return "".join(f"{i}\n{_ts_srt(c.start)} --> {_ts_srt(c.end)}\n{c.text}\n\n" for i, c in enumerate(cues, start=1))


def _ts_ass(t: float) -> str:
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360_000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def to_ass(cues: list[Cue], width: int, height: int, style: dict, bottom_safe: float = 0.0) -> str:
    """ASS for one output canvas (PlayRes = canvas, so libass never stretches the text). Size and outline are shares
    of the short side; the bottom margin keeps the cues above the channel's bottom safe zone (F3x §7)."""
    unit = min(width, height)
    size = round(style["font_size_share"] * unit)
    outline = max(1, round(style["outline_share"] * unit))
    margin_v = int(height * max(style["margin_v_share"], bottom_safe + style["safe_gap_share"]))
    side = int(width * style["side_margin_share"])
    head = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {width}\nPlayResY: {height}\nWrapStyle: 2\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{style['font']},{size},&H00FFFFFF,&H00FFFFFF,&H00141414,&H64000000,"
        f"-1,0,0,0,100,100,0,0,1,{outline},0,2,{side},{side},{margin_v},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
    body = "".join(f"Dialogue: 0,{_ts_ass(c.start)},{_ts_ass(c.end)},Default,,0,0,0,,"
                   f"{c.text.replace(chr(10), chr(92) + 'N')}\n" for c in cues)
    return head + body


def cues_from(rows: list[dict]) -> list[Cue]:
    return [Cue(float(r["start"]), float(r["end"]), str(r["text"])) for r in rows]


def keep_speech(segments: list[dict], cfg: dict) -> list[dict]:
    """Drop faster-whisper segments that are probably not speech (game sound, music hallucinations)."""
    out = []
    for s in segments:
        if s.get("no_speech_prob", 0.0) > cfg["no_speech_prob_max"]:
            continue
        if s.get("avg_logprob", 0.0) < cfg["avg_logprob_min"]:
            continue
        if len((s.get("text") or "").strip()) < cfg["min_chars"]:
            continue
        out.append(s)
    return out
