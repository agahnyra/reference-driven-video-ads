"""G10: the clip's own sound on tactile beats.

Where a slot shows a tactile action (a peel, a press, a click, an unboxing) its own sound plays, quietly under the
voice (``tactile_sound.under_voice_db``), when nobody speaks in it, no wind is heard and the sound has a clear
transient over its floor. Code decides from observable inputs: the render events in the slot, the clip's description
(written by the clip analysis model, which observes; the keywords are code), the clip's speech analysis and a signal
check of the slot's audio. The render applies the decision per slot (unmute + level) and reports it."""
from __future__ import annotations

import math
import re
import subprocess

from app.core.rules import load_settings


def cfg_of() -> dict:
    return load_settings("audio").get("tactile_sound")


def cue_of(description: str | None, event_kinds: list[str], cfg: dict) -> tuple[str | None, str]:
    """(cue, evidence): a tactile render event in the slot, else a cue word in the clip description (whole word,
    any case, any language listed). None when neither."""
    for k in event_kinds:
        if k in cfg["event_kinds"]:
            return k, f"render event {k}"
    text = (description or "").casefold()
    for cue, words in cfg["description_words"].items():
        for w in words:
            if re.search(r"(?<!\w)" + re.escape(w.casefold()), text):
                return cue, f"clip description: {w}"
    return None, ""


def sound_check(path: str, start: float, dur: float, cfg: dict, sr: int = 16000) -> dict:
    """Signal check of a slot's own sound (clip seconds ``start`` for ``dur``): level (dBFS RMS), the share of
    energy under ``wind_hz`` (wind and handling rumble), the transient (the loudest 10 ms against the median
    10 ms, dB) and ``loudness_lufs``, the action's loudness as heard: the loudest momentary loudness (EBU R128,
    400 ms, K-weighted; ``momentary_loudness``), the measure the voiceover's -16 LUFS is comparable with. The slot
    RMS averages the action with the quiet around it and would set a short click far too loud. No audio stream
    or silence: level None."""
    import numpy as np

    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, start):.3f}", "-t", f"{dur:.3f}", "-i", path,
                        "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"], capture_output=True)
    x = np.frombuffer(p.stdout, np.int16).astype(np.float64) / 32768.0 if p.returncode == 0 else np.zeros(0)
    if len(x) < sr * 0.1 or float(np.abs(x).max(initial=0.0)) < 1e-5:
        return {"level_dbfs": None, "lf_share": None, "transient_db": None}
    spec = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    lf = float(spec[f < cfg["wind_hz"]].sum() / max(spec.sum(), 1e-20))
    w = int(0.01 * sr)
    k = len(x) // w
    e = (x[: k * w].reshape(k, w) ** 2).mean(axis=1)
    tr = 10 * math.log10(max(float(e.max()), 1e-20) / max(float(np.median(e)), 1e-20))
    lvl = 10 * math.log10(max(float((x ** 2).mean()), 1e-20))
    return {"level_dbfs": round(lvl, 1), "lf_share": round(lf, 3), "transient_db": round(tr, 1),
            "loudness_lufs": momentary_loudness(path, start, dur)}


def momentary_loudness(path: str, start: float, dur: float, floor: float = -70.0) -> float | None:
    """The loudest EBU R128 momentary loudness (LUFS, 400 ms window, K-weighted; ffmpeg ebur128) of the window;
    None when it never rises above ``floor`` (silence)."""
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{max(0.0, start):.3f}", "-t", f"{dur:.3f}",
                        "-i", path, "-vn", "-af", "ebur128=framelog=info", "-f", "null", "-"],
                       capture_output=True, text=True)
    ms = [float(x) for x in re.findall(r"M:\s*(-?[0-9.]+)", p.stderr)]
    top = max(ms, default=floor)
    return round(top, 1) if top > floor else None


def gain_db(check: dict | None, cfg: dict) -> float | None:
    """The gain (dB) that brings a kept slot's action to ``target_lufs``: against its momentary loudness, else
    (no loudness measured) against the slot RMS. The render clamps it (edit_tools tactile_level)."""
    c = check or {}
    ref = c.get("loudness_lufs") if c.get("loudness_lufs") is not None else c.get("level_dbfs")
    return None if ref is None else round(target_lufs(cfg) - ref, 1)


def decide(cue: str | None, evidence: str, has_speech: bool, check: dict | None, cfg: dict) -> dict:
    """Pure per-slot decision: {"keep", "cue", "reason", "under_voice_db"}. Keep only with a cue, no speech in the
    slot, a measured sound above ``min_level_dbfs``, at most ``max_lf_share`` of its energy under ``wind_hz``
    (no wind) and a transient of at least ``min_transient_db`` (the action is heard, not a hiss)."""
    out = {"keep": False, "cue": cue, "under_voice_db": cfg["under_voice_db"], "check": check}
    if not cfg.get("enabled"):
        return {**out, "reason": "off"}
    if cue is None:
        return {**out, "reason": "no tactile cue"}
    if has_speech:
        return {**out, "reason": f"{evidence}; speech in the slot"}
    c = check or {}
    if c.get("level_dbfs") is None or c["level_dbfs"] < cfg["min_level_dbfs"]:
        return {**out, "reason": f"{evidence}; no usable sound (level {c.get('level_dbfs')})"}
    if c["lf_share"] > cfg["max_lf_share"]:
        return {**out, "reason": f"{evidence}; wind or rumble ({c['lf_share']:.2f} of the energy under "
                                 f"{cfg['wind_hz']} Hz)"}
    if c["transient_db"] < cfg["min_transient_db"]:
        return {**out, "reason": f"{evidence}; no clear transient ({c['transient_db']:.1f} dB)"}
    return {**out, "keep": True, "reason": f"{evidence}; clean transient {c['transient_db']:.1f} dB, "
                                          f"low end {c['lf_share']:.2f}"}


def target_lufs(cfg: dict) -> float:
    """The level the render brings a kept slot's sound to: ``under_voice_db`` under the voiceover level."""
    return round(load_settings("audio").get("voiceover")["lufs"] + cfg["under_voice_db"], 1)
