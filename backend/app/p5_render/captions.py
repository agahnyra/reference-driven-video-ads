"""Voiceover captions burned in by the render (text_styles.json voice_captions; spec: F3x design §18.17).

The audio plan keeps every spoken word with its output-timeline timing (plan_meta.audio.subtitles.words, C1) and
the rule of where no caption may appear (audio.json subtitles_burn: no caption under a headline, none from the end
card on). The render decides how the captions look: short phrases in a large bold face, centred in the text zone
(under the progress bar and the game HUD, above the platform's bottom overlay) and the word being spoken lit in the
brand colour (karaoke), one ASS event per word so libass draws it without effects. Pure functions; the edit report
records the result (R8)."""
from __future__ import annotations

import math
from dataclasses import dataclass

from PIL import ImageFont

from app.p4_planning.audio.subtitles import Word, burn_cues
from app.p5_render.style import font_path


@dataclass(frozen=True)
class Phrase:
    start: float
    end: float
    lines: list[list[Word]]  # the phrase's words, line by line

    @property
    def words(self) -> list[Word]:
        return [w for ln in self.lines for w in ln]


def _hidden(t: float, hide: list[tuple[float, float]], until: float | None) -> bool:
    return (until is not None and t >= until) or any(a <= t < b for a, b in hide)


def phrases(words: list[Word], hide: list[tuple[float, float]], until: float | None, cfg: dict) -> list[Phrase]:
    """Short caption phrases of the spoken words (the audio cue builder with the caption style's limits, so a
    phrase never runs into a headline window or the end card), each word kept with its own timing."""
    keep = [w for w in words if not _hidden((w.start + w.end) / 2, hide, until)]
    cues, _ = burn_cues(words, hide, until, cfg["max_chars_per_line"], cfg["max_lines"], cfg["max_phrase_sec"],
                        cfg["min_phrase_sec"], cfg["min_words_per_line"])
    out: list[Phrase] = []
    p = 0
    for c in cues:
        lines_txt = [ln.split() for ln in c.text.split("\n")]
        toks = [t for ln in lines_txt for t in ln]
        k = next((j for j in range(p, len(keep) - len(toks) + 1)
                  if [w.text for w in keep[j:j + len(toks)]] == toks), None)
        if k is None:  # the cue builder never rewrites words; a mismatch means nothing to light, skip the phrase
            continue
        ws, p = keep[k:k + len(toks)], k + len(toks)
        lines, i = [], 0
        for ln in lines_txt:
            lines.append(ws[i:i + len(ln)])
            i += len(ln)
        out.append(Phrase(c.start, c.end, lines))
    return out


def ass_color(rgb: tuple[int, ...], alpha: float = 1.0) -> str:
    """&HAABBGGRR (ASS alpha 00 = opaque)."""
    a = int(round(255 * (1 - alpha)))
    return f"&H{a:02X}{rgb[2]:02X}{rgb[1]:02X}{rgb[0]:02X}"


def _ts(t: float, up: bool | None) -> str:
    """ASS time; up True/False rounds a phrase's outer edge inward (start up, end down, so a phrase never reaches a
    headline window or the end card), None rounds a word boundary inside a phrase to the nearest centisecond (the
    same value ends one word event and starts the next: no blank frame between them)."""
    cs = (round(t * 100) if up is None else math.ceil(t * 100 - 1e-6) if up else math.floor(t * 100 + 1e-6))
    h, cs = divmod(max(0, cs), 360_000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def ass_size(font_name: str, em_px: int) -> int:
    """ASS Fontsize for an em size: libass scales a font so that ascender + descender = Fontsize."""
    asc, desc = ImageFont.truetype(str(font_path(font_name)), 1000).getmetrics()
    return int(round(em_px * (asc + desc) / 1000))


def fit_em(texts: list[str], font_name: str, em_px: int, max_w: int, floor_px: int, tracking: float = 0.0
           ) -> int:
    """Largest em size ≤ em_px (down to floor_px) at which every caption line fits max_w."""
    size = em_px
    while size > floor_px:
        f = ImageFont.truetype(str(font_path(font_name)), size)
        if all(f.getlength(t) + tracking * size * max(0, len(t) - 1) <= max_w for t in texts):
            break
        size = max(floor_px, int(size * 0.96))
    return size


def _case(text: str, mode: str | None) -> str:
    return text.upper() if mode == "upper" else text


def caption_ass(phs: list[Phrase], canvas: tuple[int, int], zone: tuple[int, int], cfg: dict,
                colors: dict[str, tuple[int, ...]], side_px: int) -> tuple[str, dict]:
    """ASS for the canvas (PlayRes = canvas): every phrase at one place in the text zone (block centre at
    `anchor_share` of the zone height), one event per spoken word with that word in the highlight colour (or one
    event per phrase without karaoke). Returns the script and the style record for the edit report."""
    W, H = canvas
    unit = min(W, H)
    em_want = int(cfg["font_size_share"] * unit)
    floor = int(cfg["min_font_share"] * unit)
    texts = [_case(" ".join(w.text for w in ln), cfg.get("case")) for p in phs for ln in p.lines]
    em = fit_em(texts, cfg["font"], em_want, W - 2 * side_px, floor) if texts else em_want
    size = ass_size(cfg["font"], em)
    outline = max(1, round(cfg["outline_share"] * em))
    shadow = max(0, round(cfg["shadow_share"] * em))
    z0, z1 = zone
    line_h = size * cfg["line_spacing"]
    half = line_h * cfg["max_lines"] / 2
    cy = z0 + cfg["anchor_share"] * (z1 - z0)
    cy = int(round(min(max(cy, z0 + half), z1 - half)))
    base, hi = ass_color(colors["text"]), ass_color(colors["highlight"])
    head = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {W}\nPlayResY: {H}\nWrapStyle: 2\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Cap,{cfg['ass_font']},{size},{base},{base},{ass_color(colors['outline'])},"
        f"{ass_color(colors['shadow'], cfg['shadow_alpha'])},0,0,0,0,100,100,0,0,1,{outline},{shadow},5,"
        f"{side_px},{side_px},0,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
    pos = f"\\an5\\pos({W // 2},{cy})"
    body: list[str] = []
    events = 0
    for p in phs:
        ws = p.words

        def text(active: int | None, p: Phrase = p) -> str:
            k, out = 0, []
            for ln in p.lines:
                parts = []
                for w in ln:
                    t = _case(w.text, cfg.get("case"))
                    parts.append(f"{{\\c{hi}}}{t}{{\\c{base}}}" if k == active else t)
                    k += 1
                out.append(" ".join(parts))
            return "\\N".join(out)
        fade = f"\\fad({int(cfg['pop_in_ms'])},0)"
        if not cfg.get("karaoke") or len(ws) < 2:
            body.append(f"Dialogue: 0,{_ts(p.start, True)},{_ts(p.end, False)},Cap,,0,0,0,,{{{pos}{fade}}}"
                        f"{text(0 if cfg.get('karaoke') else None)}\n")
            events += 1
            continue
        for k, w in enumerate(ws):
            a = _ts(p.start, True) if k == 0 else _ts(w.start, None)
            b = _ts(p.end, False) if k == len(ws) - 1 else _ts(ws[k + 1].start, None)
            if b <= a:
                continue
            body.append(f"Dialogue: 0,{a},{b},Cap,,0,0,0,,"
                        f"{{{pos}{fade if k == 0 else ''}}}{text(k)}\n")
            events += 1
    rec = {"style": "voice_captions", "font": cfg["font"], "font_px": em, "font_px_wanted": em_want,
           "ass_fontsize": size, "center_px": [W // 2, cy], "zone_px": [z0, z1], "karaoke": bool(cfg.get("karaoke")),
           "phrases": len(phs), "words": sum(len(p.words) for p in phs), "events": events,
           "phrase_windows": [[round(p.start, 3), round(p.end, 3)] for p in phs]}
    return head + "".join(body), rec
