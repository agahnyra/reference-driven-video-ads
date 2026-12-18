"""F5c voiceover essentials (F5c design §2: G-2, G-5, G-6):

- **On/off per brief:** the voiceover is on when BRIEF.voiceover is set ({lang?, voice?}); null = off (ERD field, no
  new column). Off keeps the script, generates no audio and spends nothing.
- **Preset voices only:** the voice must be in ``audio.json`` ``fal_tts.voices`` for the model family; no cloning
  endpoint is mapped (F5c §4). An unknown voice falls back to the language default, with a warning.
- **Cost guard (G-5):** before any call the lines that are not in the cache are priced from fal.json; the plan's
  spend plus that estimate must stay within ``voiceover.max_usd_per_plan``, else nothing is generated ("script
  only"). An unknown price counts as over the cap.
- **Line cache (G-5):** a line is keyed by text, voice, model, language and stability; a cached line is reused at
  no cost (an UC12 edit pays only for the changed lines).
- **Timeouts and retries (G-6):** each line runs under ``line_timeout_sec`` with ``retries`` more attempts; lines
  already paid stay cached when a later line fails.
Keys come only from .env through the provider adapters; nothing here logs them."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core import storage
from app.core.rules import load_settings
from app.p4_planning.audio.subtitles import Word
from app.p4_planning.audio.tts import Speech, strip_tags

log = logging.getLogger(__name__)
CACHE_DIR = "audio_library/tts_cache"


def enabled_for(brief: Any) -> bool:
    return getattr(brief, "voiceover", None) is not None


# ----------------------------------------------------------------------------- voices (preset catalogue)
def family_of(model: str) -> str | None:
    spec = load_settings("audio").get("fal_tts")["models"].get(model)
    return spec["family"] if spec else None


def is_native(voice: str | None, lang: str) -> bool | None:
    """Naturalness standard N-4: is ``voice`` a native speaker of ``lang``? From ``fal_tts.
    voice_catalog`` (voice ids, with their native languages) and ``preset_native_langs`` (the named ElevenLabs
    presets are native English voices). None when the voice is unknown."""
    ft = load_settings("audio").get("fal_tts")
    cat = (ft.get("voice_catalog") or {}).get(voice or "")
    if cat is not None:
        return lang[:2] in cat.get("native", [])
    if voice in sum((ft.get("voices") or {}).values(), []):
        return lang[:2] in (ft.get("preset_native_langs") or [])
    return None


def choose_voice(requested: str | None, lang: str, model: str | None) -> tuple[str | None, list[dict]]:
    """(voice, warnings). Catalogue presets and catalogue voice ids only; None lets the provider pick its language
    default. N-4: a requested voice that is not a native speaker of the language is replaced by the language's
    native default, with a warning (e.g. an English preset requested for a Turkish brief)."""
    ft = load_settings("audio").get("fal_tts")
    fam = family_of(model) if model else None
    ids = ft.get("default_voice_ids") or {}  # a voice by its ElevenLabs id (config, not code)
    allowed = (ft["voices"].get(fam or "", []) + ([v for v in ids.values() if v] + list(ft.get("voice_catalog") or {})
                                                  if fam == "elevenlabs" else []) if fam else [])
    default = (ids.get(lang) or ft["default_voices"].get(lang)) if fam in (None, "elevenlabs") else None
    if not requested:
        return default, []
    if requested in allowed and is_native(requested, lang) is False and is_native(default, lang):
        return default, [{"ref": "docs/plan/07_dogallik_standardi.md N-4", "rule": "voiceover_voice",
                          "level": "warning", "source": "user decision 2026-12-11 (native voice per language)",
                          "check": "voice_not_native", "voice": requested,
                          "message": f"voice '{requested}' is not a native {lang} speaker; the native default "
                                     f"'{default}' is used"}]
    if not fam or requested in allowed:
        why = (ft.get("voice_cautions") or {}).get(lang, {}).get(requested)
        return requested, ([] if not why else [{
            "ref": "W2 §8 TTS voice evaluation (2026-12-07)", "rule": "voiceover_voice", "level": "warning",
            "source": "design decision (Whisper CER on Turkish ad lines, ai-providers evaluation)",
            "check": "voice_language_caution", "voice": requested,
            "message": f"voice '{requested}' {why}; '{default}' read the {lang} lines without errors"}])
    return default, [{"ref": "F5c §4 (preset voices only)", "rule": "voiceover_voice", "level": "warning",
                      "source": "design decision (no cloning; provider presets only)", "check": "unknown_voice",
                      "voice": requested, "message": f"voice '{requested}' is not a preset of {model}; "
                                                     f"the default '{default}' is used"}]


# ----------------------------------------------------------------------------- cache
def line_key(text: str, voice: str | None, model: str, lang: str | None, stability: float | None,
             context: tuple[str | None, str | None] | None = None, seed: int | None = None) -> str:
    """Cache key of one generated line or take. ``context`` (previous/next text) only when it was sent: the same
    words read in another context sound different; ``seed`` only when sent (best-of-N takes)."""
    raw = json.dumps([text.strip(), voice, model, lang, stability] + ([list(context)] if context else [])
                     + ([["seed", seed]] if seed is not None else []), ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def _meta_path(key: str) -> Path:
    return storage.abspath(f"{CACHE_DIR}/{key}.json")


def cache_get(key: str, dst: Path) -> Speech | None:
    """The cached line copied to ``dst`` (keeping its extension), or None."""
    mp = _meta_path(key)
    if not mp.exists():
        return None
    try:
        m = json.loads(mp.read_text(encoding="utf-8"))
        src = storage.abspath(m["file"])
        if not src.exists():
            return None
    except (json.JSONDecodeError, KeyError):
        return None
    out = dst.with_suffix(src.suffix)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, out)
    return Speech(out, m["duration"], [Word(w[0], w[1], w[2]) for w in m["words"]], m["voice_id"], m["model_id"],
                  m.get("timing_source", "provider"), 0.0)


def cache_put(key: str, sp: Speech) -> None:
    src = Path(sp.path)
    rel = f"{CACHE_DIR}/{key}{src.suffix}"
    dst = storage.abspath(rel)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    _meta_path(key).write_text(json.dumps({
        "file": rel, "duration": sp.duration, "words": [[w.text, w.start, w.end] for w in sp.words],
        "voice_id": sp.voice_id, "model_id": sp.model_id, "timing_source": sp.timing_source,
        "paid_usd": sp.cost_usd}, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------------------- cost
def estimate_usd(model: str, text: str) -> float | None:
    from app.core.fal import estimate_cost
    from app.core.rules import load_settings as ls

    spec = load_settings("audio").get("fal_tts")["models"].get(model) or {}
    return estimate_cost(model, {spec.get("text_arg", "text"): text}, {}, ls("fal").get("pricing")).get(
        "est_cost_usd")


@dataclass
class Synthesis:
    speech: dict[int, Speech] = field(default_factory=dict)
    cached: list[int] = field(default_factory=list)
    paid_usd: float = 0.0
    estimate_usd: float | None = 0.0
    failed: dict[int, str] = field(default_factory=dict)
    status: str = "generated"
    reason: str | None = None


def is_cached(tts: Any, ln: dict, voice: str | None, lang: str) -> bool:
    """Whether ``synthesize`` would read this line from the cache (the same key, no copy, no call)."""
    model = tts.model() if hasattr(tts, "model") else getattr(tts, "name", "tts")
    cfg = getattr(tts, "cfg", None) if hasattr(tts, "cfg") else None
    stability = ((cfg.get("stability_by_lang") or {}).get((lang or "")[:2], cfg.get("stability"))
                 if isinstance(cfg, dict) else None)
    ctx = (ln.get("previous_text"), ln.get("next_text")) if bool(getattr(tts, "supports_context", lambda: False)()) \
        else None
    key = line_key(ln["text"], voice, model, lang, stability, ctx if ctx and any(ctx) else None, ln.get("seed"))
    return _meta_path(key).exists()


def synthesize(tts: Any, lines: list[dict], voice: str | None, lang: str, spent_usd: float,
               dst_of, allowance_usd: float = 0.0) -> Synthesis:
    """One call per uncached non-empty line, under the per-plan cap, with timeout and retries. ``dst_of(slot_id)``
    gives the plan file path of the line. ``allowance_usd``: a one-time per-plan allowance granted on
    top of the cap, summed from the plan's allowance ledger (``allowance.total``); the spent counter stays true (R8)."""
    from app.p4_planning.audio.auto_music import with_deadline

    vo = load_settings("audio").get("voiceover")
    model = tts.model() if hasattr(tts, "model") else getattr(tts, "name", "tts")
    cfg = getattr(tts, "cfg", None) if hasattr(tts, "cfg") else None
    stability = ((cfg.get("stability_by_lang") or {}).get((lang or "")[:2], cfg.get("stability"))
                 if isinstance(cfg, dict) else None)
    ctx_ok = bool(getattr(tts, "supports_context", lambda: False)())
    out = Synthesis()
    todo: list[tuple[dict, str]] = []
    for ln in lines:
        if not ln["text"]:
            continue
        ctx = (ln.get("previous_text"), ln.get("next_text")) if ctx_ok else None
        key = line_key(ln["text"], voice, model, lang, stability, ctx if ctx and any(ctx) else None,
                       ln.get("seed"))
        hit = cache_get(key, dst_of(ln["slot_id"]))
        if hit is not None:
            out.speech[ln["slot_id"]] = hit
            out.cached.append(ln["slot_id"])
        else:
            todo.append((ln, key))
    if not todo:
        return out
    price = getattr(tts, "estimate_usd", None)
    ests = [price(ln["text"]) if price else None for ln, _ in todo]
    est = None if any(e is None for e in ests) else round(sum(ests), 4)
    out.estimate_usd = est
    cap = vo["max_usd_per_plan"] + max(0.0, float(allowance_usd or 0.0))
    if est is None or spent_usd + est > cap + 1e-9:
        out.status = "over_cap"
        out.reason = (f"script only: the voiceover would cost ≈ ${est if est is not None else '?'} with "
                      f"${spent_usd:.4f} already spent; the per-plan cap is ${cap:.2f}")
        return out
    for ln, key in todo:
        err = None
        for attempt in range(vo["retries"] + 1):
            try:
                kw = ({"previous_text": ln.get("previous_text"), "next_text": ln.get("next_text")}
                      if ctx_ok else {})
                if ln.get("seed") is not None:
                    kw["seed"] = ln["seed"]
                sp = with_deadline(lambda ln=ln, kw=kw: tts.synthesize(ln["text"], dst_of(ln["slot_id"]), voice,
                                                                       lang, **kw),
                                   vo["line_timeout_sec"], f"voiceover slot {ln['slot_id']}")
                out.speech[ln["slot_id"]] = sp
                out.paid_usd = round(out.paid_usd + float(sp.cost_usd or 0.0), 5)
                cache_put(key, sp)
                err = None
                break
            except Exception as e:  # noqa: BLE001  (network, quota, timeout; the message never holds a key)
                err = f"{type(e).__name__}: {str(e)[:200]}"
                log.warning("voiceover slot %s attempt %d failed: %s", ln["slot_id"], attempt + 1, err)
        if err:
            out.failed[ln["slot_id"]] = err
    if out.failed:
        out.status = "failed"
        out.reason = "; ".join(f"slot {k}: {v}" for k, v in out.failed.items())
    return out


# ----------------------------------------------------------------------------- one take
@dataclass
class TakeGroup:
    """The words of one slot inside the one-take narration."""
    slot_id: int
    text: str     # as heard (subtitles, word alignment)
    spoken: str   # as sent to the model (with audio tags when the model reads them)


@dataclass
class TakeSegment:
    slot_id: int
    src_in: float    # cut of the take (seconds in the take file)
    src_out: float
    onset: float     # first word, from src_in
    speech: float    # first word to last word
    words: list[Word] = field(default_factory=list)  # relative to src_in

    @property
    def duration(self) -> float:
        return round(self.src_out - self.src_in, 3)


def _close_marks(rows: list[tuple[int | None, str, str]]) -> list[tuple[int | None, str, str]]:
    """The one take reads the planned punctuation as written.

    The read must be the stored script (R8). Adding "." to every sentence would turn "yapışır," into "yapışır,."
    and put a full stop between "keep moving" and "and find the exit". A sentence that ends in any mark (a comma,
    a dash) is kept; one that ends on a letter or digit runs on into a next sentence that starts in lower case,
    and only otherwise (before a capital, or the last one) is closed with "." (pure)."""
    out = []
    for i, (sid, text, spoken) in enumerate(rows):
        t, sp = text.strip(), spoken.strip()
        nxt = rows[i + 1][1].strip() if i + 1 < len(rows) else ""
        if t and t[-1].isalnum() and not (nxt[:1].isalpha() and nxt[:1].islower()):
            t, sp = t + ".", sp + "."
        out.append((sid, t, sp))
    return out


def with_context(lines: list[dict]) -> list[dict]:
    """Separate lines (no take) with their neighbours' text, for endpoints that take ``previous_text`` /
    ``next_text`` (``lines`` in timeline order; empty lines are skipped)."""
    said = [ln for ln in lines if ln.get("text")]
    out = []
    for i, ln in enumerate(said):
        out.append({**ln, "previous_text": said[i - 1]["text"] if i else None,
                    "next_text": said[i + 1]["text"] if i + 1 < len(said) else None})
    return out


def take_groups(lines: list[dict], slot_order: dict[int, int], planned: dict | None, tags_ok: bool,
                slot_of_number: dict[int, int], delivery: dict | None = None) -> tuple[list[TakeGroup], list[str]]:
    """The one-take narration as consecutive slot groups (pure). ``planned``: the planning ``plan_meta.voiceover``
    in narration mode (contract: {"mode": "narration", "sentences": [{"text", "anchor":
    {"slot_id", "kind": "start"} | null, "tags"?}]}); a sentence with an anchor starts a group on that slot, one
    without joins the group before it and flows on; the first one must be anchored. ``slot`` (the slot number)
    is read too. Without a valid narration the slot lines are the groups. Tags ("excited" or "[excited]") lead
    the sentence when the model reads them and are dropped otherwise. Returns (groups, notes).

    ``delivery`` ({"cfg": audio.json voiceover_delivery, "lang", "model", "names"?}):
    the tags are kept only when in the closed catalogue for the language and model, emphasis (capitals, ellipses)
    is held to its limits per sentence (the product and brand ``names`` aside), and the language's ``lead_tags``
    open the read; every change is a note."""
    from app.p4_planning.audio import delivery as dl

    notes: list[str] = []

    def shape(text: str, tags: list) -> tuple[str, str]:  # (as shown, as spoken)
        if delivery is None:
            tg = [t if str(t).startswith("[") else f"[{t}]" for t in tags]
            return text, (" ".join(tg + [text]) if tags_ok and tg else text)
        text, en = dl.limit_emphasis(text, delivery["cfg"], delivery["lang"], delivery.get("names") or ())
        tg, tn = dl.clean_tags(tags, delivery["cfg"], delivery["lang"], delivery["model"])
        notes.extend(en + tn)
        return text, " ".join(tg + [text])

    rows: list[tuple[int | None, str, str]] = []
    pl = planned or {}
    sents = (pl.get("sentences") or []) if pl.get("mode", "narration") == "narration" else []
    if sents:
        last = -1
        for i, s in enumerate(sents):
            ok = isinstance(s, dict)
            anchor = (s.get("anchor") or {}) if ok else {}
            sid = anchor.get("slot_id") if anchor.get("slot_id") in slot_order else slot_of_number.get(
                s.get("slot") if ok else None)
            text = strip_tags(str(s.get("text") or "")) if ok else ""
            unanchored = ok and not anchor and s.get("slot") is None
            if not text or (sid is None and not (unanchored and rows)) or (sid is not None and slot_order[sid] < last):
                notes.append(f"plan_meta.voiceover.sentences[{i}] is not usable (empty, an unknown or out-of-order "
                             f"anchor, or an unanchored first sentence); the slot lines are read instead")
                rows = []
                break
            if sid is not None:
                last = slot_order[sid]
            text, spoken = shape(text, list(s.get("tags") or []))
            rows.append((sid, text, spoken))
    if not rows:
        for ln in sorted((x for x in lines if x.get("text")), key=lambda x: slot_order.get(x["slot_id"], 0)):
            text = strip_tags(ln["text"])
            if text and ln["slot_id"] in slot_order:
                text, spoken = shape(text, [])
                rows.append((ln["slot_id"], text, spoken))
    rows = _close_marks(rows)
    groups: list[TakeGroup] = []
    for sid, text, spoken in rows:
        if groups and (sid is None or groups[-1].slot_id == sid):
            groups[-1].text += " " + text
            groups[-1].spoken += " " + spoken
        else:
            groups.append(TakeGroup(sid, text, spoken))
    if delivery is not None and groups and dl.catalogue(delivery["cfg"], delivery["lang"], delivery["model"]):
        lead = (delivery["cfg"].get("lead_tags") or {}).get((delivery["lang"] or "")[:2]) or []
        if lead:
            groups[0].spoken = " ".join(f"[{t}]" for t in lead) + " " + groups[0].spoken
    return groups, notes


def split_take(words: list[Word], groups: list[TakeGroup], duration: float, pre_pad: float,
               post_pad: float) -> list[TakeSegment]:
    """Cut the take into its slot groups at its own pauses (pure). ``words`` are the take's words aligned to the
    plain script (one per token, in order). A cut sits ``post_pad`` after a group's last word and ``pre_pad``
    before the next group's first word, at the middle of the pause when it is shorter than both."""
    counts = [len(re.findall(r"\S+", g.text)) for g in groups]
    if len(words) != sum(counts) or not words:
        raise ValueError(f"take words ({len(words)}) do not match the script ({sum(counts)} words)")
    spans, i = [], 0
    for c in counts:
        spans.append(words[i:i + c])
        i += c
    cuts_in, cuts_out = [max(0.0, spans[0][0].start - pre_pad)], []
    for a, b in zip(spans, spans[1:], strict=False):
        e, s = a[-1].end, b[0].start
        mid = (e + s) / 2 if s > e else s
        cuts_out.append(min(e + post_pad, mid) if s > e else s)
        cuts_in.append(max(s - pre_pad, mid) if s > e else s)
    last = spans[-1][-1].end  # a file shorter than its timestamps (a provider quirk) never cuts before them
    cuts_out.append(min(max(duration or 0.0, last), last + post_pad))
    out = []
    for g, ws, a, b in zip(groups, spans, cuts_in, cuts_out, strict=True):
        out.append(TakeSegment(g.slot_id, round(a, 3), round(b, 3), round(ws[0].start - a, 3),
                               round(ws[-1].end - ws[0].start, 3),
                               [Word(w.text, round(w.start - a, 3), round(w.end - a, 3)) for w in ws]))
    return out


def junctions(words: list[Word], ends: str, max_pause: float) -> list[tuple[float, float]]:
    """The take's sentence junctions (a word ending in one of ``ends`` followed by another word) as (time in the
    take: the middle of the pause, room: how much longer the pause may get before it reaches ``max_pause``)."""
    out = []
    for a, b in zip(words, words[1:], strict=False):
        if a.text.rstrip()[-1:] in ends:
            gap = max(0.0, b.start - a.end)
            out.append((round((a.end + max(a.end, b.start)) / 2, 3), round(max(0.0, max_pause - gap), 3)))
    return out


@dataclass
class Stretch:
    """One stretch of the take between the pauses before two anchored sentences (seconds in the take) and the
    sentence-end pauses inside it that may grow: [(time, room)]."""
    a: float
    b: float
    joints: list[tuple[float, float]] = field(default_factory=list)

    @property
    def room(self) -> float:
        return sum(r for _, r in self.joints)


def stretches_of(words: list[Word], firsts: list[float], ends: str, max_pause: float, max_ratio: float,
                 duration: float) -> list[Stretch]:
    """The take cut into ``len(firsts) + 1`` stretches, in the middle of the pause before each anchored sentence's
    first word (``firsts``, in order). A sentence-end pause may grow to ``max_pause`` even after its stretch is
    slowed by ``max_ratio`` (its room counts the pause as already slowed); the pause before an anchored sentence
    belongs to the stretch before it."""
    bounds = []
    for f in firsts:
        pe = max((w.end for w in words if w.end <= f + 1e-6), default=None)
        bounds.append(round((pe + f) / 2, 3) if pe is not None else f)
    edges = [0.0, *bounds, max(duration, words[-1].end if words else 0.0)]
    out = [Stretch(edges[k], edges[k + 1]) for k in range(len(edges) - 1)]
    for a, b in zip(words, words[1:], strict=False):
        if a.text.rstrip()[-1:] not in ends:
            continue
        gap = max(0.0, b.start - a.end)
        t = round((a.end + max(a.end, b.start)) / 2, 3)
        room = round(max(0.0, max_pause - gap * max_ratio), 3)
        for st in out:
            if st.a < t <= st.b + 1e-6 and room > 1e-6:
                st.joints.append((t, room))
                break
    return out


def land_plan(x0: list[float], lo: list[float], hi: list[float], add_lo: list[float], add_hi: list[float],
              total_lo: float, total_hi: float,
              pref: list[float] | None = None) -> tuple[list[float] | None, int | None]:
    """Time to add to each stretch of the take (pure); a take never falls back to per-slot placement.

    Anchor j's first word is read at ``x0[j]`` on the output and must land in [lo[j], hi[j]] (an
    unbounded side is +-inf); stretch k (k = 0..n, the last after the last anchor) may change by
    [add_lo[k], add_hi[k]] seconds (negative: faster); the whole read by [total_lo, total_hi] (the video end, the
    N-2 rate window). The least change that keeps every later constraint reachable is taken, as late as it can be;
    with ``pref`` (N-3: anchors all on the window edge would repeat the voice-to-cut offset) anchor j
    lands as near as it can to ``x0[j] + pref[j]`` instead. Returns (seconds per stretch, None) or (None, the
    first anchor that cannot land even on its own with the ones before it; n: only the whole read's limits
    fail)."""
    adds = _land_once(x0, lo, hi, add_lo, add_hi, total_lo, total_hi, pref)
    if adds is not None:
        return adds, None
    inf = float("inf")
    for k in range(len(x0)):
        if _land_once(x0[:k + 1], lo[:k + 1], hi[:k + 1], add_lo[:k + 2], add_hi[:k + 2], -inf, inf) is None:
            return None, k
    return None, len(x0)


def _land_once(x0: list[float], lo: list[float], hi: list[float], add_lo: list[float], add_hi: list[float],
               total_lo: float, total_hi: float, pref: list[float] | None = None) -> list[float] | None:
    n = len(x0)
    lows = [a - x for a, x in zip(lo, x0, strict=True)] + [total_lo]
    highs = [b - x for b, x in zip(hi, x0, strict=True)] + [total_hi]
    can = [(lows[n], highs[n])]
    for j in range(n - 1, -1, -1):
        nlo, nhi = can[0]
        can.insert(0, (max(lows[j], nlo - add_hi[j + 1]), min(highs[j], nhi - add_lo[j + 1])))
    out, prev = [], 0.0
    for j in range(n + 1):
        a, b = max(can[j][0], prev + add_lo[j]), min(can[j][1], prev + add_hi[j])
        if a > b + 1e-6:
            return None
        s = min(max(pref[j] if pref is not None and j < n else prev, a), b)
        out.append(round(s - prev, 4))
        prev = s
    return out


def realize(st: list[Stretch], adds: list[float], min_ratio_step: float,
            slow_first: float = 0.0) -> tuple[list[float], list[tuple[float, float]]]:
    """Seconds per stretch as (tempo ratio per stretch: output length / take length, pauses [(time, seconds)]): an
    addition goes into the stretch's sentence-end pauses first (shared in proportion to their room), the rest
    slows the stretch; a cut speeds it up. A ratio within ``min_ratio_step`` of 1 is left at 1. ``slow_first``
    (the slow fit: 1 / ratio - 1): that share of the stretch's length is slowed before any pause grows,
    so a read that is short for its cuts is slowed toward the estimate instead of padded; 0 leaves it unchanged."""
    ratios, pauses = [], []
    for s, d in zip(st, adds, strict=True):
        length = max(1e-6, s.b - s.a)
        q = min(max(d, 0.0), max(0.0, slow_first) * length)
        p = min(max(d - q, 0.0), s.room)
        if p > 1e-6:
            pauses += [(t, round(p * r / s.room, 3)) for t, r in s.joints]
        r = 1.0 + (d - p) / length
        ratios.append(1.0 if abs(r - 1.0) < min_ratio_step else round(r, 5))
    return ratios, [x for x in pauses if x[1] > 1e-3]


def land(sp: Speech, st: list[Stretch], ratios: list[float], pauses: list[tuple[float, float]], dst: Path) -> Speech:
    """The take landed: each stretch time-stretched by its ratio (rubberband, pitch and formants kept) and
    silence put into its pauses; the word times follow. Written as 16-bit WAV at the take's own rate."""
    import subprocess
    import tempfile
    from dataclasses import replace

    import librosa
    import numpy as np
    import soundfile as sf

    y, sr = librosa.load(str(sp.path), sr=None, mono=True)
    parts, maps, pos = [], [], 0.0
    for k, (s, r) in enumerate(zip(st, ratios, strict=True)):
        i0 = int(round(s.a * sr))
        i1 = len(y) if k == len(st) - 1 else int(round(s.b * sr))
        seg = y[i0:i1]
        if r != 1.0 and len(seg) > 0.05 * sr:
            with tempfile.TemporaryDirectory() as td:
                src, out = Path(td) / "in.wav", Path(td) / "out.wav"
                sf.write(str(src), seg, sr, subtype="PCM_16")
                subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-af",
                                f"rubberband=tempo={1 / r:.5f}:formant=preserved:pitchq=quality", str(out)],
                               check=True)
                seg, _ = sf.read(str(out), dtype="float32")
                if seg.ndim > 1:
                    seg = seg.mean(axis=1)
        ra = len(seg) / max(1, i1 - i0)
        mine = sorted((t, x) for t, x in pauses if s.a < t <= s.b + 1e-6)
        last, chunks = 0, []
        for t, x in mine:
            i = min(len(seg), max(last, int(round((t - s.a) * ra * sr))))
            chunks += [seg[last:i], np.zeros(int(round(x * sr)), dtype=seg.dtype)]
            last = i
        chunks.append(seg[last:])
        parts += chunks
        maps.append((s.a, s.b, pos, ra, mine))
        pos += (len(seg) + sum(int(round(x * sr)) for _, x in mine)) / sr
    y2 = np.concatenate(parts) if parts else y
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), y2, sr, subtype="PCM_16")

    def moved(t: float) -> float:
        for k, (a, b, p0, ra, mine) in enumerate(maps):
            if t < b or k == len(maps) - 1:
                return round(p0 + (max(t, a) - a) * ra + sum(x for tt, x in mine if tt <= t + 1e-9), 3)
        return t

    words = [Word(w.text, moved(w.start), moved(w.end)) for w in sp.words]
    return replace(sp, path=dst, duration=round(len(y2) / sr, 3), words=words)


def place_take(segs: list[TakeSegment], slot_starts: list[float], lead_in: float, max_lead: float,
               end: float) -> list[float]:
    """Output start of each take segment (pure). The first group's first word comes ``lead_in`` after its cut, as
    a separate line did. Each next group keeps the take's own pause after the previous one (it flows), but its
    first word comes no earlier than ``max_lead`` before its cut (a J-cut) and, when the take would wait longer,
    ``lead_in`` after it; a group never starts before the previous one ends (it may run into the next slot, an
    L-cut). Then the segments are pulled back, closing the pauses from the end, so the last one ends by ``end``."""
    starts: list[float] = []
    for k, (sg, cut) in enumerate(zip(segs, slot_starts, strict=True)):
        if k == 0:
            onset = cut + lead_in
        else:
            natural = starts[-1] + (sg.src_in - segs[k - 1].src_in) + sg.onset  # as in the take
            onset = natural if natural >= cut + lead_in else max(natural, cut - max_lead)
        starts.append(onset - sg.onset)
    limit = end
    for k in range(len(starts) - 1, -1, -1):
        starts[k] = max(0.0, min(starts[k], limit - segs[k].duration))
        limit = starts[k]
    return [round(s, 3) for s in starts]


# ----------------------------------------------------------------------------- loudness (F3x-4 mix)
def line_gains_db(lines: list[tuple[float, float | None]], target_lufs: float, max_gain_db: float,
                  max_trim_db: float) -> dict:
    """F5c G-7: every voiceover line is brought to ``target_lufs`` on its own, so one line does not jump out or
    sink under the bed (separately generated lines can differ by several dB). Each line's gain is
    the plan gain (``plan_gain_db``) plus a trim towards the target, the trim clamped to ±``max_trim_db`` and the
    gain to ±``max_gain_db``; a line that cannot be measured keeps the plan gain. Returns the plan result plus
    ``line_gains_db`` (same order as ``lines``) and the level spread before/after (measured lines)."""
    plan = plan_gain_db(lines, target_lufs, max_gain_db)
    pg = plan["gain_db"]
    gains, before, after = [], [], []
    for _, v in lines:
        if v is None:
            gains.append(pg)
            continue
        g = max(pg - max_trim_db, min(pg + max_trim_db, target_lufs - v))
        g = max(-max_gain_db, min(max_gain_db, g))
        gains.append(round(g, 2))
        before.append(v + pg)
        after.append(v + g)
    return {**plan, "line_gains_db": gains, "max_trim_db": max_trim_db,
            "line_spread_db": {"before": _spread(before), "after": _spread(after)}}


def _spread(xs: list[float]) -> float | None:
    return round(max(xs) - min(xs), 2) if xs else None


def plan_gain_db(lines: list[tuple[float, float | None]], target_lufs: float, max_gain_db: float) -> dict:
    """One gain for all voiceover lines of a plan so the voice sits at ``target_lufs`` before the master stage.
    ``lines``: (duration, integrated LUFS) per line (None: not measurable). The plan loudness is the
    duration-weighted energy mean of the lines, so the read keeps its own dynamics (an excited hook stays louder
    than a calm feature line); the gain is clamped to ±``max_gain_db``."""
    ok = [(d, v) for d, v in lines if v is not None and d > 0]
    if not ok:
        return {"gain_db": 0.0, "measured_lufs": None, "target_lufs": target_lufs, "note": "not measurable"}
    e = sum(d * 10 ** (v / 10) for d, v in ok) / sum(d for d, _ in ok)
    measured = 10 * math.log10(e)
    gain = max(-max_gain_db, min(max_gain_db, target_lufs - measured))
    return {"gain_db": round(gain, 2), "measured_lufs": round(measured, 2), "target_lufs": target_lufs,
            "clamped": abs(target_lufs - measured) > max_gain_db}
