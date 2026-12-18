"""F3x-4 (PQ-6, PQ-11): the code-decided SFX layer. A whoosh on whip/zoom transitions, an impact on the reward
accent (and impacts and headline slams), a riser into the end card with a hit on its start, and a short hit when the
call-to-action button appears. Times come from the render edit events (``edit_events``) on the output timeline;
nothing here is a model judgement.

The sounds are a small procedural pack synthesised in code from the recipe in ``audio.json`` ``sfx_pack`` (own work,
license ``generated``; no third-party audio, R9). Each sound is normalised to the same short-term level; the layer
level of each kind is set in ``sfx_layer.levels_db`` and a sound that overlaps the voiceover is lowered by
``under_voice_db`` (it ducks with the music). ``place`` is pure; ``ensure_pack`` / ``sfx_for_render`` write files."""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from app.core import storage
from app.core.rules import load_settings

CODE_VERSION = "sfx_synth@1.0"
SOUNDS = ("whoosh", "impact", "riser", "hit", "click", "pop", "ding", "peel")  # G4 palette


# ----------------------------------------------------------------------------- synthesis (pure, deterministic)
def _svf_bandpass(x: np.ndarray, fc: np.ndarray, q: float, sr: int) -> np.ndarray:
    """Chamberlin state-variable band-pass with a per-sample centre frequency."""
    f = 2.0 * np.sin(np.pi * np.minimum(fc, sr / 6.0) / sr)
    damp = 1.0 / q
    low = band = 0.0
    out = np.empty_like(x)
    for i in range(len(x)):
        high = x[i] - low - damp * band
        band += f[i] * high
        low += f[i] * band
        out[i] = band
    return out


def _pinkish(rng: np.random.Generator, n: int) -> np.ndarray:
    w = rng.standard_normal(n)
    b = np.empty(n)
    acc = 0.0
    for i in range(n):  # one-pole low-pass mixed with white: a softer, less hissy noise
        acc = 0.97 * acc + 0.03 * w[i]
        b[i] = acc
    return 0.6 * b / (np.abs(b).max() + 1e-9) + 0.4 * w / (np.abs(w).max() + 1e-9)


def _expsweep(a: float, b: float, u: np.ndarray) -> np.ndarray:
    return a * (b / a) ** u


def _tone(freq: np.ndarray, sr: int) -> np.ndarray:
    return np.sin(2 * np.pi * np.cumsum(freq) / sr)


def synth(name: str, r: dict, sr: int, seed: int) -> np.ndarray:
    """One sound of the pack, stereo float (n, 2), before normalisation."""
    rng = np.random.default_rng(seed)
    n = int(r["dur"] * sr)
    t = np.arange(n) / sr
    u = t / r["dur"]
    if name == "whoosh":
        p = r["peak_share"]
        rise = np.clip(u / p, 0, 1)
        fall = np.clip((1 - u) / (1 - p), 0, 1)
        env = np.where(u < p, rise ** 2, fall ** 1.5)
        fc = np.where(u < p, _expsweep(r["f_lo"], r["f_hi"], rise), _expsweep(r["f_lo"] * 1.5, r["f_hi"], fall))
        ch = [_svf_bandpass(_pinkish(rng, n), fc, r["q"], sr) * env for _ in range(2)]
        pan = r["pan"] * (2 * u - 1)  # left to right through the cut
        return np.stack([ch[0] * np.cos((pan + 1) * np.pi / 4), ch[1] * np.sin((pan + 1) * np.pi / 4)], axis=1)
    if name == "impact":
        f0, f1 = r["sub_hz"]
        sub = _tone(_expsweep(f0, f1, np.clip(t / r["sub_decay"], 0, 1)), sr) * np.exp(-t / r["sub_decay"])
        body = _tone(np.full(n, r["body_hz"]), sr) * np.exp(-t / r["body_decay"])
        click = rng.standard_normal(n) * np.exp(-t / (r["click_ms"] / 1000))
        mono = sub + 0.5 * body + r["click_mix"] * click
        out = []
        for _ in range(2):
            tail = _svf_bandpass(_pinkish(rng, n), np.full(n, r["tail_hz"]), 1.0, sr)
            x = mono + r["tail_mix"] * tail * np.exp(-t / r["tail_decay"])
            out.append(np.tanh(r["drive"] * x) / math.tanh(r["drive"]))
        return np.stack(out, axis=1)
    if name == "riser":
        shape = u ** r["curve"]
        fc = _expsweep(r["f_lo"], r["f_hi"], u)
        f0, f1 = r["tone_hz"]
        tone = sum(_tone(_expsweep(f0 * k, f1 * k, u), sr) / k for k in (1, 2, 3))
        out = []
        for _ in range(2):
            noise = _svf_bandpass(rng.standard_normal(n), fc, 1.2, sr)
            out.append((noise + r["tone_mix"] * tone) * shape)
        return np.stack(out, axis=1)  # ends right at the cut (the end fade is short)
    if name in ("hit", "ding"):  # ding: a longer bell (G4), same recipe shape as the hit
        env = np.exp(-t / r["decay"]) * np.clip(t / (r["attack_ms"] / 1000), 0, 1)
        mono = sum(_tone(np.full(n, f), sr) / (i + 1) for i, f in enumerate(r["tones_hz"])) * env
        mono += 0.3 * rng.standard_normal(n) * np.exp(-t / (r["click_ms"] / 1000))
        return np.stack([mono, mono], axis=1)
    if name == "click":  # a short mechanical tick: band-passed noise burst and a tiny tone
        env = np.exp(-t / (r["decay_ms"] / 1000))
        x = _svf_bandpass(rng.standard_normal(n), np.full(n, r["band_hz"]), r["q"], sr) * env
        x += r["tone_mix"] * _tone(np.full(n, r["tone_hz"]), sr) * np.exp(-t / (r["tone_decay_ms"] / 1000))
        return np.stack([x, x], axis=1)
    if name == "pop":  # a bubble pop: a sine whose pitch drops fast
        f0, f1 = r["sweep_hz"]
        env = np.exp(-t / (r["decay_ms"] / 1000)) * np.clip(t / (r["attack_ms"] / 1000), 0, 1)
        x = _tone(_expsweep(f0, f1, np.clip(t / (r["sweep_ms"] / 1000), 0, 1)), sr) * env
        return np.stack([x, x], axis=1)
    if name == "peel":  # tape or film peeled off: band-passed noise with sparse crackle, swelling, then let go
        env = np.clip(u / r["peak_share"], 0, 1) ** 1.5 * np.clip((1 - u) / (1 - r["peak_share"]), 0, 1)
        crackle = (rng.random(n) < r["crackle_per_sec"] / sr) * rng.standard_normal(n) * r["crackle_mix"]
        out = []
        for _ in range(2):
            noise = _svf_bandpass(rng.standard_normal(n) + crackle, _expsweep(r["f_lo"], r["f_hi"], u), r["q"], sr)
            out.append(noise * env)
        return np.stack(out, axis=1)
    raise ValueError(f"unknown sound {name}")


def end_fade(x: np.ndarray, sr: int, ms: float) -> np.ndarray:
    """Cosine fade over the last ``ms``: no sound ends with a click."""
    k = min(len(x), int(ms / 1000 * sr))
    if k > 1:
        x = x.copy()
        x[-k:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, k)))[:, None]
    return x


def normalise(x: np.ndarray, sr: int, rms_dbfs: float, peak_dbfs: float, window_sec: float) -> np.ndarray:
    """The loudest ``window_sec`` window at ``rms_dbfs`` (all sounds at one short-term level), the peak never above
    ``peak_dbfs``."""
    mono = x.mean(axis=1)
    w = max(1, int(window_sec * sr))
    sq = np.convolve(mono ** 2, np.ones(w) / w, mode="valid") if len(mono) >= w else np.array([np.mean(mono ** 2)])
    rms = math.sqrt(float(sq.max())) + 1e-12
    y = x * (10 ** (rms_dbfs / 20) / rms)
    peak = float(np.abs(y).max()) + 1e-12
    lim = 10 ** (peak_dbfs / 20)
    return y * (lim / peak) if peak > lim else y


def peak_offset(x: np.ndarray, sr: int) -> float:
    """Time of the sound's loudest moment (the whoosh centre that sits on the cut)."""
    return round(float(np.argmax(np.abs(x).mean(axis=1))) / sr, 3)


# ----------------------------------------------------------------------------- pack (files + AUDIO_FILE rows)
def _pack_cfg() -> dict:
    return load_settings("audio").get("sfx_pack")


def recipe_hash(name: str, pack: dict) -> str:
    body = json.dumps({"code": CODE_VERSION, "sound": pack[name], "norm": pack["normalise"]}, sort_keys=True)
    return hashlib.sha1(body.encode()).hexdigest()[:10]


def render_sound(name: str, pack: dict, sr: int) -> tuple[np.ndarray, float]:
    seed = int(recipe_hash(name, pack), 16) % (2 ** 32)
    x = end_fade(synth(name, pack[name], sr, seed), sr, pack[name]["end_fade_ms"])
    nm = pack["normalise"]
    x = normalise(x, sr, nm["rms_dbfs"], nm["peak_dbfs"], nm["window_sec"])
    return x, peak_offset(x, sr)


def ensure_pack(db) -> dict[str, dict]:
    """The pack's WAV files under audio_library/sfx_pack (made once per recipe) and their AUDIO_FILE rows
    (type sfx, license generated, source names the recipe). {name: {"audio_file": AudioFile, "path", "peak_sec",
    "duration"}}."""
    from scipy.io import wavfile

    from app.models import AudioFile

    pack = _pack_cfg()
    sr = load_settings("render").get("output")["sample_rate"]
    out: dict[str, dict] = {}
    for name in SOUNDS:
        h = recipe_hash(name, pack)
        rel = f"audio_library/sfx_pack/{name}_{h}.wav"
        path = storage.abspath(rel)
        side = path.with_suffix(".json")
        if not path.exists() or not side.exists():
            x, pk = render_sound(name, pack, sr)
            path.parent.mkdir(parents=True, exist_ok=True)
            wavfile.write(str(path), sr, x.astype(np.float32))
            side.write_text(json.dumps({"peak_sec": pk, "duration": round(len(x) / sr, 3), "recipe": pack[name],
                                        "code": CODE_VERSION}), encoding="utf-8")
        meta = json.loads(side.read_text(encoding="utf-8"))
        af = db.query(AudioFile).filter(AudioFile.file_path == rel).one_or_none()
        if af is None:
            af = AudioFile(type="sfx", source=f"code:{CODE_VERSION}:{name}:{h}", license="generated",
                           attribution_text=None, bpm=None, file_path=rel)
            db.add(af)
            db.flush()
        out[name] = {"audio_file": af, "path": path, "peak_sec": meta["peak_sec"], "duration": meta["duration"]}
    return out


def resolve_sounds(db, prefer: str = "curated",
                   exclude_terms: list[str] | tuple[str, ...] = ()) -> dict[str, list[dict]]:
    """Variants per sound: the curated generated pack (sfx_library manifest selection) where it has the sound and
    ``prefer`` is "curated", else the procedural sound (fallback). Each variant: {"id", "origin", "audio_file",
    "path", "peak_sec", "duration"}; curated files get their AUDIO_FILE row (license generated, source = fal
    endpoint and request id) on first use. ``exclude_terms``: curated variants whose prompt names one are skipped
    (a sound left without variants falls back to the procedural one)."""
    from app.models import AudioFile
    from app.p4_planning.audio.sfx_library import curated_sounds

    proc = ensure_pack(db)
    cur = (curated_sounds(exclude_terms) if prefer == "curated" else None) or {}
    out: dict[str, list[dict]] = {}
    for name in SOUNDS:
        vs = []
        for v in cur.get(name, []):
            af = db.query(AudioFile).filter(AudioFile.file_path == v["rel"]).one_or_none()
            if af is None:
                af = AudioFile(type="sfx", source=f"fal:{v['endpoint']}:{v['request_id']}", license="generated",
                               attribution_text=None, bpm=None, file_path=v["rel"])
                db.add(af)
                db.flush()
            vs.append({"id": v["id"], "origin": "curated", "audio_file": af, "path": v["path"],
                       "peak_sec": v["peak_sec"], "duration": v["duration"]})
        if not vs:
            p = proc[name]
            vs = [{"id": f"procedural:{name}", "origin": "procedural", **p}]
        out[name] = vs
    return out


# ----------------------------------------------------------------------------- placement (pure)
@dataclass
class Placement:
    kind: str        # what it marks: transition kind / climax_accent / end_card / cta_button ...
    sound: str       # whoosh / impact / riser / hit
    t: float         # the moment it marks (output timeline)
    start: float     # file start on the output timeline
    end: float
    level_db: float
    under_voice: bool
    variant: str = ""  # which file of the sound (curated variants rotate so repeats differ)
    on_word: bool = False  # its loud part overlaps a spoken word: it steps back further (VO intelligibility)
    shift: float = 0.0  # G4: moved this much (s) into a gap between words, or after a clashing sound (CTA ding)
    vs_voice_db: float | None = None  # G4 / N-7: its short-term level against the voice's peak level (dB)

    def as_dict(self) -> dict:
        return asdict(self)


def _overlaps(a: float, b: float, spans: list[tuple[float, float]]) -> bool:
    return any(a < y and x < b for x, y in spans)


def intent_events(intents: dict, slots: list[tuple[int, float, float]], words: list[list] | None,
                  events: list[dict], cfg: dict) -> tuple[list[dict], list[dict]]:
    """N-7: the storyboard's SFX intent per slot (plan_meta.storyboard_sfx, {slot_id: text}) as placements.

    Each clause (split on ``;`` and ``,``) takes the first sound word of ``cfg['words']`` (e.g. taps -> click);
    clauses on ``cfg['skip_terms']`` (the end card: its riser and CTA sound are placed already) are left out. Its
    moment: a quoted spoken word ('koy') at that word's start in the slot; "at <s>" at the slot start plus s; else
    (or a quoted word not spoken, e.g. peel 'zip') the visible event of ``cfg['visible_kinds']`` in the slot
    nearest its middle (``motion_peak``: the slot's motion peak as measured by the render); else none (noted).
    ``slots``: (slot_id, start, end); ``words``: [[text, start, end]] of the voiceover. Returns (events, notes)
    (pure)."""
    out: list[dict] = []
    notes: list[dict] = []
    toks = [(re.sub(r"\W", "", str(w[0]).casefold()), float(w[1])) for w in words or []]
    for sid, a, b in slots:
        text = str((intents or {}).get(str(sid)) or (intents or {}).get(sid) or "")
        for clause in [c.strip() for c in re.split(r"[;,]", text) if c.strip()]:
            low = clause.casefold()
            if any(t in low for t in cfg.get("skip_terms", [])):
                continue
            snd = next((cfg["words"][w] for w in re.findall(r"[a-z]+", low) if w in cfg["words"]), None)
            if snd is None:
                notes.append({"slot_id": sid, "intent": clause, "why": "no sound word"})
                continue
            q = re.search(r"'([^']+)'", clause)
            at = re.search(r"\bat (\d+(?:\.\d+)?)", low)
            t = None
            if q:  # a quoted spoken word; a quoted sound name ('zip') is no word: the visible moment below
                key = re.sub(r"\W", "", q.group(1).casefold())
                t = next((s0 for w, s0 in toks if a - 0.3 <= s0 < b and key and w.startswith(key)), None)
            elif at:
                t = a + float(at.group(1)) if a + float(at.group(1)) < b else None
            if t is None and not at:
                vis = [float(e["t"]) for e in events if e.get("kind") in cfg["visible_kinds"] and a <= e["t"] < b]
                t = min(vis, key=lambda x: (abs(x - (a + b) / 2), x)) if vis else None
            if t is None:
                notes.append({"slot_id": sid, "intent": clause, "why": "no spoken word or visible moment for it"})
                continue
            out.append({"kind": "intent", "sound": snd, "t": round(t, 3), "slot_id": sid, "intent": clause})
    return out, notes


def _longest_gap(placed: list[Placement], until: float) -> tuple[float, float, float]:
    """The longest stretch without a sound from 0 to ``until`` (the end card): (start, end, length); a sound
    marks its moment, a riser its start (N-7)."""
    marks = sorted([0.0, until] + [p.start if p.sound == "riser" else p.t for p in placed
                                   if (p.start if p.sound == "riser" else p.t) < until])
    best = max(zip(marks, marks[1:], strict=False), key=lambda x: x[1] - x[0], default=(0.0, until))
    return best[0], best[1], best[1] - best[0]


def density_cap(max_per_20s: float, total: float) -> int:
    """The most placements whose density (count x 20 / total) stays within ``max_per_20s``, the N-7 QA maximum.

    Rounded down, never below one: ``round`` would give 12 for 19.77 s, which is 12.14 per 20 s."""
    return max(1, math.floor(max_per_20s * total / 20.0 + 1e-6))


def place(events: list[dict], end_card_start: float | None, total: float, climax_start: float | None,
          speech: list[tuple[float, float]], sounds: dict[str, dict | list[dict]],
          cfg: dict, words: list[tuple[float, float]] | None = None,
          voice_peak_db: float | None = None) -> tuple[list[Placement], dict]:
    """Code decision of the SFX layer. ``sounds``: {name: {"peak_sec", "duration"} or a list of such variants; the
    n-th placed use of a sound takes variant n modulo their number}. Candidates in priority order
    (``cfg['priority']``); a candidate within ``min_gap_sec`` of a placed moment is skipped (the riser leads into
    the end-card hit and is never counted against it); at most ``max_per_video``. Without an accent event inside the
    climax slot the impact falls on the climax start (PQ-6: the reward always has a hit).
    Kinds in ``cfg['secondary']`` (headline slams) are placed after every primary moment, quieter by
    ``level_offset_db`` and never within ``guard_sec`` of a placed moment; a sound whose lead-in would start before
    0 s is skipped (it cannot land on its moment). With voiceover ``words`` (start, end), a sound whose loud part
    (``word_window_sec`` after a hit's peak, before a riser's end) overlaps a word is lowered by ``on_word_db``,
    else one that overlaps speech by ``under_voice_db``. The two are not added: stacked, they put every sound
    about 15 dB down and none was heard.

    G4 (creative direction), with ``cfg['voice']`` and a voiceover (``voice_peak_db``, the
    voice's short-term peak level in dBFS): each sound sits ``below_voice_peak_db[sound]`` under the voice peak
    (impact / ding 5 dB, click / pop / peel 9, whoosh / riser 11), with no under-voice step; a sound whose moment
    falls on a word first moves into the nearest gap between words, at most ``word_gap_shift_sec`` away, else it
    is lowered by ``on_word_db``. Kinds in ``never_skip`` (the CTA ding) that clash with a placed sound move to
    ``min_gap_sec`` after it (at most ``never_skip_max_shift_sec``) instead of being dropped, and do not count
    against the limit. The limit is ``density_per_20s`` max scaled to the video length, rounded down
    (``density_cap``)."""
    until = end_card_start if end_card_start is not None else total
    cands: list[tuple[str, str, float]] = []
    kinds_of = {k: snd for snd, ks in cfg["sounds_for"].items() for k in ks}
    for e in events:
        snd = e.get("sound") if e.get("kind") == "intent" else kinds_of.get(str(e.get("kind")))
        if snd and 0 <= e["t"] <= total:
            if snd in cfg.get("after_end_card", ["hit"]) or e["t"] < until:  # the CTA sound after the card
                cands.append((str(e["kind"]), snd, float(e["t"])))
    accent = [c for c in cands if c[1] == "impact" and climax_start is not None
              and climax_start - cfg["min_gap_sec"] <= c[2] <= until]
    if cfg["climax_fallback"] and climax_start is not None and not accent and climax_start < until:
        cands.append(("climax_start", "impact", climax_start))
    ec = cfg["end_card"]
    if end_card_start is not None:
        if ec.get("riser"):
            cands.append(("end_card", "riser", end_card_start))
        if ec.get("hit"):
            cands.append(("end_card", ec["hit"], end_card_start))
    prio = {s: i for i, s in enumerate(cfg["priority"])}
    sec = cfg.get("secondary") or {}
    minor = set(sec.get("kinds", []))
    # PQ-6: where the per-sound cap applies (voice.max_by_sound, with a voiceover)
    # the kinds of one sound rank by ``kind_priority`` before time, so the cap keeps the climax and end-card hits
    # over earlier action punches; without a voiceover there is no cap and the time order stays (RQ2)
    capped = voice_peak_db is not None and bool((cfg.get("voice") or {}).get("max_by_sound"))
    krank = {k: i for i, k in enumerate(cfg.get("kind_priority") or [])} if capped else {}
    # every primary moment first; the storyboard's SFX intents before the rest (N-7)
    cands.sort(key=lambda c: (c[0] in minor, c[0] != "intent", prio.get(c[1], 99), krank.get(c[0], len(krank)),
                              c[2]))
    vcfg = cfg.get("voice") if voice_peak_db is not None else None
    keep = set((vcfg or {}).get("never_skip", []))
    dens = cfg.get("density_per_20s")
    cap = density_cap(dens[1], total) if dens else cfg["max_per_video"]
    fc = cfg.get("gap_fill") or {}
    fills = set((fc.get("sounds_for") or {}) if fc.get("enabled") else ())
    # a visible primary moment the density cap skipped (e.g. a press inside a long silent gap) may come back as a
    # fill; it then counts as one
    readmit = set(fc.get("readmit_kinds") or []) if fills else set()
    if readmit:
        fills.add("readmit")
    aim = fc.get("target_gap_sec", fc.get("max_gap_sec"))
    reserve = sum(1 for c in cands if c[0] in keep)  # N-7: the CTA ding counts toward the density too

    # N-7: a re-admitted fill whose sound is already at its
    # per-sound cap (voice.max_by_sound, with a voiceover) takes ``gap_fill.capped_fallback`` (impact -> hit) instead
    # of being dropped by that cap; same moment, same count; without a voiceover there is no cap (RQ2)
    swaps: dict[tuple[str, float], str] = {}
    fallback = fc.get("capped_fallback") or {}
    voff = cfg.get("variant_offset") or {}  # a set ad's place in the set rotates these sounds' variants

    def run(cands: list[tuple[str, str, float]]) -> tuple[list[Placement], list[dict], dict[str, int]]:
        placed: list[Placement] = []
        skipped: list[dict] = []
        used: dict[str, int] = {}
        counted = 0
        swaps.clear()
        for kind, snd, t in cands:
            if kind == "readmit" and vcfg and fallback.get(snd) in sounds:
                most = (vcfg.get("max_by_sound") or {}).get(snd)
                if most is not None and used.get(snd, 0) >= most:
                    swaps[(kind, t)] = snd = fallback[snd]
            vs = sounds[snd] if isinstance(sounds[snd], list) else [sounds[snd]]
            s = vs[(used.get(snd, 0) + voff.get(snd, 0)) % len(vs)]
            is_minor = kind in minor
            gap = max(cfg["min_gap_sec"], sec.get("guard_sec", 0.0)) if is_minor else cfg["min_gap_sec"]
            t0, shift = t, 0.0
            clash = [p for p in placed if abs(p.t - t) < gap - 1e-6 and "riser" not in (p.sound, snd)]
            if clash and kind in keep:  # G4: the CTA ding moves after the clashing sound, never dropped
                moved = round(max(p.t for p in clash) + gap, 3)
                if moved - t0 <= vcfg["never_skip_max_shift_sec"] + 1e-6 and \
                        moved + s["duration"] - s["peak_sec"] <= total:
                    t, shift = moved, round(moved - t0, 3)
                    clash = [p for p in placed if abs(p.t - t) < gap - 1e-6 and "riser" not in (p.sound, snd)]
            on_word = False
            if words and snd != "riser":
                hit = _in_word(t, words, (vcfg or {}).get("word_pad_sec", 0.0))
                if hit and vcfg:  # G4: into the nearest gap between words, at most word_gap_shift_sec away
                    to = _word_gap(t, words, vcfg["word_gap_shift_sec"], vcfg.get("word_pad_sec", 0.0))
                    if to is not None and not any(abs(p.t - to) < gap - 1e-6 for p in placed if p.sound != "riser"):
                        shift, t = round(shift + to - t, 3), round(to, 3)
                        hit = False
                if vcfg:
                    on_word = hit
                else:
                    ww = cfg.get("word_window_sec", 0.0)
                    on_word = ww > 0 and _overlaps(t, t + ww, words)
            elif words and snd == "riser" and not vcfg:
                ww = cfg.get("word_window_sec", 0.0)
                on_word = ww > 0 and _overlaps(t - ww, t, words)
            if snd == "riser":
                start, end = t - s["duration"], t
            else:
                start = t - s["peak_sec"]
                end = start + s["duration"]
            lead_in = start < -1e-6
            start, end = round(max(0.0, start), 3), round(min(total, end), 3)
            full = counted >= cap - reserve and kind not in keep and kind not in fills
            most = ((vcfg or {}).get("max_by_sound") or {}).get(snd)  # G4: with a voiceover
            many = most is not None and used.get(snd, 0) >= most
            if clash or lead_in or full or many or end - start <= 0:
                reason = ("too close to " + clash[0].kind if clash else "lead-in before 0 s" if lead_in
                          else f"at most {most} {snd}" if many else "limit or no room")
                skipped.append({"kind": kind, "sound": snd, "t": round(t0, 3), "reason": reason})
                continue
            under = _overlaps(start, end, speech)
            off = (sec.get("level_offset_db", 0.0) if is_minor else
                   fc.get("level_offset_db", 0.0) if kind in fills else 0.0)
            vs_voice = None
            if vcfg:  # G4 spec section 4: under the voice peak by role, the word step only when it could not move
                level = (voice_peak_db - vcfg["below_voice_peak_db"][snd] - vcfg["sfx_ref_dbfs"]
                         + (cfg.get("on_word_db", 0.0) if on_word else 0.0) + off)
                vs_voice = round(level + vcfg["sfx_ref_dbfs"] - voice_peak_db, 2)
            else:
                level = (cfg["levels_db"][snd]
                         + (cfg.get("on_word_db", 0.0) if on_word else cfg["under_voice_db"] if under else 0.0) + off)
            placed.append(Placement(kind, snd, round(t, 3), start, end, round(level, 2), under, str(s.get("id", "")),
                                    on_word, shift, vs_voice))
            used[snd] = used.get(snd, 0) + 1
            counted += kind not in keep and kind not in fills
        return placed, skipped, used

    placed, skipped, used = run(cands)
    filled: list[dict] = []
    if fills:
        # N-7: a stretch without a sound longer than max_gap_sec before the end card gets one on a visible event
        # inside it (a hard cut, a freeze; ``gap_fill.sounds_for``), the one that best splits it, quieter by
        # ``level_offset_db``; a riser counts from its start (it is heard from there). It aims at ``target_gap_sec``,
        # a margin under QA's limit (a 2.51 s gap fails a 2.5 s limit)
        pool = sorted({(str(e["kind"]), fc["sounds_for"][str(e["kind"])], float(e["t"])) for e in events
                       if str(e.get("kind")) in fc["sounds_for"] and 0 < float(e["t"]) < until}
                      | {("readmit", snd, t) for k, snd, t in cands if k in readmit and 0 < t < until},
                      key=lambda x: (x[2], x[0]))
        extra: list[tuple[str, str, float]] = []
        for _ in range(len(pool)):
            g = _longest_gap(placed, until)
            if g[1] - g[0] <= aim + 1e-6:
                break
            mid = (g[0] + g[1]) / 2
            free = [c for c in pool if g[0] + cfg["min_gap_sec"] <= c[2] <= g[1] - cfg["min_gap_sec"]
                    and c not in extra]
            if not free:
                break
            # the moment nearest the middle; on a tie an edit event before a re-admitted one
            extra.append(min(free, key=lambda c: (abs(c[2] - mid), c[0] == "readmit", c[2])))
            placed, skipped, used = run(cands + extra)
        filled = [{"kind": k, "sound": swaps.get((k, t), snd), "t": t} for k, snd, t in extra]
        # back under the cap: the least important sound whose removal opens no gap over max_gap_sec goes first
        while len(placed) > cap:
            longest = _longest_gap(placed, until)[2]
            gone = []
            # the density cap is QA's hard limit, target_gap_sec a margin: when no removal keeps every gap under the
            # aim, one that stays under max_gap_sec is allowed
            for room in (max(aim, longest) + 1e-6, max(fc["max_gap_sec"], longest) + 1e-6):
                gone = [q for q in placed if q.kind not in keep and q.kind != "end_card" and q.sound != "impact"
                        and _longest_gap([x for x in placed if x is not q], until)[2] <= room]
                if gone:
                    break
            if not gone:
                break
            near = {id(q): min((abs(q.t - x.t) for x in placed if x is not q), default=99.0) for q in gone}
            q = max(gone, key=lambda q: (q.kind != "intent", prio.get(q.sound, 99), -near[id(q)], q.t))
            placed = [x for x in placed if x is not q]
            skipped.append({"kind": q.kind, "sound": q.sound, "t": q.t, "reason": "over the density cap (N-7)"})
    placed.sort(key=lambda p: p.start)
    info = {"placed": len(placed), "skipped": skipped, "limit": cap}
    if fills:
        info["gap_fill"] = {"added": filled, "longest_gap_sec": round(_longest_gap(placed, until)[2], 2),
                            "max_gap_sec": fc["max_gap_sec"], "target_gap_sec": aim}
    if dens and total > 0:  # N-7: density and audibility, the audio-side measures
        info["n7"] = {"sfx_per_20s": round(len(placed) * 20.0 / total, 2),
                      "sfx_min_vs_voice_db": min((p.vs_voice_db for p in placed if p.vs_voice_db is not None),
                                                 default=None)}
    return placed, info


def _in_word(t: float, words: list[tuple[float, float]], pad: float) -> bool:
    return any(a - pad < t < b + pad for a, b in words)


def _word_gap(t: float, words: list[tuple[float, float]], max_shift: float, pad: float) -> float | None:
    """G4 (pure): the nearest moment to ``t`` outside every word (each word widened by ``pad``), at most
    ``max_shift`` away; None when there is none."""
    ws = sorted((a - pad, b + pad) for a, b in words)
    cands = [x for a, b in ws for x in (a, b) if abs(x - t) <= max_shift + 1e-9
             and not any(p < x < q for p, q in ws)]
    return round(min(cands, key=lambda x: (abs(x - t), x)), 3) if cands else None


# ----------------------------------------------------------------------------- render entry
def _voice_peak(db, a) -> float | None:
    """The voiceover's short-term peak level as mixed (dBFS): the 95th percentile of its 100 ms RMS levels plus
    the item gain, over every voiceover item (G4: the SFX levels hang off it)."""
    from app.p4_planning.audio.naturalness import levels_db
    from app.p4_planning.audio.service import items_of

    vals = []
    for it, af in items_of(db, a):
        if af.type != "voiceover":
            continue
        try:
            _, lv = levels_db(str(storage.abspath(af.file_path)), 0.1, 0.05)
        except Exception:  # noqa: BLE001 - a file that cannot be read leaves the fixed levels
            continue
        vals += [v + float(it.level_db or 0.0) for v in lv if v > -60.0]
    if not vals:
        return None
    vals.sort()
    return round(vals[int(0.95 * (len(vals) - 1))], 2)



def exclude_terms_for(db, plan, cfg: dict) -> list[str]:
    """Curated sounds whose prompt names one of these terms are not used for the project's conversion type
    (CATEGORY.conversion_type; sfx_layer.exclude_prompt_terms), e.g. no game UI click or coin ding in a purchase
    ad."""
    from app.models import Brief, Project

    brief = db.get(Brief, plan.brief_id)
    project = db.get(Project, brief.project_id) if brief is not None else None
    conv = project.category.conversion_type if project is not None and project.category is not None else None
    return list((cfg.get("exclude_prompt_terms") or {}).get(conv or "", []))


def sfx_for_render(db, plan, events: list[dict], end_card_start: float | None, total: float,
                   workdir: Path | None = None) -> dict:
    """Render hook (p5_render build_job, after the edit events are known): {"items": [(path, start, end, level_db)],
    "report": {...}} for the edit report (R8: every sound with its file, license and the moment it marks)."""
    from app.p4_planning.audio import set_voice
    from app.p4_planning.audio.service import _audio_plan, _meta, _timeline, items_of, voiceover_speech

    cfg = load_settings("audio").get("sfx_layer")
    if not cfg["enabled"]:
        return {"items": [], "report": {"enabled": False}}
    led = set_voice.ledger(plan) or {}  # a set ad's SFX profile (none: unchanged, RQ2)
    prof = led.get("sfx_profile_used")
    cfg = set_voice.profiled(cfg, prof, int(led.get("sfx_variant_offset") or 0))
    a = _audio_plan(db, plan)
    speech, vo_words = voiceover_speech(plan, items_of(db, a))  # speech = the spoken words
    tl = _timeline(db, plan)
    climax = next((r["start"] for r in tl if r["role"] == "climax"), None)
    pack = resolve_sounds(db, cfg["prefer"], exclude_terms_for(db, plan, cfg))
    sub = _meta(plan).get("subtitles") or {}
    words = vo_words or ([(float(w[1]), float(w[2])) for w in sub.get("words") or []]
                         if sub.get("source") == "voiceover" else [])
    vp = _voice_peak(db, a) if cfg.get("voice") and words else None
    ic = cfg.get("intents") or {}
    intents, inotes = ([], [])
    if ic.get("enabled") and (plan.plan_meta or {}).get("storyboard_sfx"):
        # N-7: the storyboard's SFX intents are placed first, then the edit's moments and the gap fill
        intents, inotes = intent_events((plan.plan_meta or {})["storyboard_sfx"],
                                        [(r["slot"].slot_id, r["start"], r["start"] + r["length"]) for r in tl],
                                        sub.get("words") if sub.get("source") == "voiceover" else None, events, ic)
    placed, info = place(events + intents, end_card_start, total, climax, speech, pack, cfg, words, vp)
    if ic.get("enabled"):
        info["intents"] = {"events": intents, "not_placed": inotes}
    if info.get("n7") is not None:
        from app.p4_planning.audio.naturalness import gate

        lim = cfg["voice"]["n7"] if cfg.get("voice") else {}
        info["n7"]["voice_peak_dbfs"] = vp
        info["n7"]["checks"] = gate(info["n7"], {
            "sfx_per_20s": {"min": cfg["density_per_20s"][0], "max": cfg["density_per_20s"][1], "gate": "N-7"},
            **({"sfx_min_vs_voice_db": {"min": lim["min_vs_voice_db"], "gate": "N-7"}} if lim else {})})
    by_id = {v["id"]: v for vs in pack.values() for v in vs}
    items = [(by_id[p.variant]["path"], p.start, p.end, p.level_db) for p in placed]
    files = {v["id"]: {"audio_file_id": v["audio_file"].audio_file_id, "license": "generated", "origin": v["origin"],
                       "source": v["audio_file"].source} for v in by_id.values()}
    return {"items": items, "report": {"enabled": True, "code": CODE_VERSION, "placements":
                                       [p.as_dict() for p in placed], **info, "files": files,
                                       "climax_start": climax, "end_card_start": end_card_start,
                                       **({"sfx_profile": {"profile": prof, "variant_offset":
                                                           led.get("sfx_variant_offset")}} if prof else {})}}
