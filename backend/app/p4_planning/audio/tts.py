"""UC09 voiceover. Primary: Fal.AI TTS (``audio.json`` → ``fal_tts``, F5b); alternative: ElevenLabs direct API.
Word timings come from the provider when it returns them; otherwise (or when their shape is not recognised) the
generated audio is aligned with faster-whisper and the script words are mapped onto the recognised words."""
from __future__ import annotations

import base64
import difflib
import re
from dataclasses import dataclass
from pathlib import Path

import httpx

from app.core import storage
from app.core.config import get_env
from app.core.rules import load_settings
from app.p4_planning.audio import fal_adapter
from app.p4_planning.audio.subtitles import Word, words_from_alignment


class TTSUnavailable(RuntimeError):
    pass


@dataclass
class Speech:
    path: Path
    duration: float
    words: list[Word]  # timestamps relative to the start of this audio file
    voice_id: str
    model_id: str
    timing_source: str = "provider"   # provider | whisper | none
    cost_usd: float | None = None


# ----------------------------------------------------------------------------- pure helpers
TAG_RE = re.compile(r"\[[^\[\]\n]{1,40}\]")


def strip_tags(text: str) -> str:
    """The text as heard: ElevenLabs audio tags ("[excited]", "[short pause]") removed (they are directions, not
    words; subtitles and word alignment use the plain text)."""
    return re.sub(r"\s+", " ", TAG_RE.sub(" ", text)).strip()


def _tok(s: str) -> str:
    return re.sub(r"[^\w]", "", s.lower())


def _merge_alignment_chunks(chunks: list[dict]) -> dict:
    """Fal's ElevenLabs endpoints return ``timestamps`` as a list of character-alignment chunks. Concatenate them;
    a chunk whose times restart below the previous end is shifted to follow it (chunk-relative times)."""
    chars: list[str] = []
    starts: list[float] = []
    ends: list[float] = []
    for c in chunks:
        cs = c.get("characters") or []
        cst = c.get("character_start_times_seconds") or []
        cen = c.get("character_end_times_seconds") or []
        n = min(len(cs), len(cst), len(cen))
        if not n:
            continue
        off = ends[-1] - float(cst[0]) if ends and float(cst[0]) < ends[-1] else 0.0
        chars += list(cs[:n])
        starts += [float(x) + off for x in cst[:n]]
        ends += [float(x) + off for x in cen[:n]]
    return {"characters": chars, "character_start_times_seconds": starts, "character_end_times_seconds": ends}


def parse_timestamps(ts) -> list[Word]:
    """Provider timestamps → words. Accepts a word list ([{text|word, start|start_time, end|end_time}], seconds or
    milliseconds), an ElevenLabs character alignment ({characters, character_start_times_seconds, …}) or a list of
    such alignment chunks (Fal)."""
    if isinstance(ts, list) and ts and all(isinstance(c, dict) and "characters" in c for c in ts):
        ts = _merge_alignment_chunks(ts)
    if isinstance(ts, dict):
        al = ts.get("alignment") or ts.get("normalized_alignment") or ts
        if "characters" in al:
            return words_from_alignment(al["characters"], al.get("character_start_times_seconds", []),
                                        al.get("character_end_times_seconds", []))
        ts = ts.get("words") or []
    if not isinstance(ts, list):
        return []
    out: list[Word] = []
    for it in ts:
        if not isinstance(it, dict):
            continue
        text = str(it.get("text", it.get("word", ""))).strip()
        s = it.get("start", it.get("start_time", it.get("start_ms")))
        e = it.get("end", it.get("end_time", it.get("end_ms")))
        if not text or s is None or e is None:
            continue
        s, e = float(s), float(e)
        if "start_ms" in it or (e > 100 and s >= 0):
            s, e = s / 1000.0, e / 1000.0
        out.append(Word(text, round(s, 3), round(e, 3)))
    return [w for w in out if w.text.strip() and not w.text.isspace()]


def align_words(script: str, asr: list[Word]) -> list[Word]:
    """Script words with times from recognised words. Matched tokens take their times; unmatched script words are
    spread evenly between their matched neighbours (subtitles show the script, timing comes from the audio)."""
    words = [w for w in re.findall(r"\S+", script)]
    if not words or not asr:
        return []
    a, b = [_tok(w) for w in words], [_tok(w.text) for w in asr]
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    times: list[tuple[float, float] | None] = [None] * len(words)
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            w = asr[blk.b + k]
            times[blk.a + k] = (w.start, w.end)
    start, end = asr[0].start, asr[-1].end
    i = 0
    while i < len(words):
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < len(words) and times[j] is None:
            j += 1
        lo = times[i - 1][1] if i > 0 else start
        hi = times[j][0] if j < len(words) else end
        step = max(0.0, hi - lo) / (j - i)
        for k in range(i, j):
            times[k] = (round(lo + step * (k - i), 3), round(lo + step * (k - i + 1), 3))
        i = j
    return [Word(w, round(t[0], 3), round(t[1], 3)) for w, t in zip(words, times, strict=True)]


def _audio_duration(path: Path) -> float:
    try:
        import librosa

        return round(float(librosa.get_duration(path=str(path))), 3)
    except Exception:  # noqa: BLE001
        return 0.0


def whisper_words(path: Path, lang: str | None) -> list[Word]:
    from app.p2_preprocess.analyzers import transcribe_words

    cfg = load_settings("preprocess").get("transcript")
    segs = transcribe_words(path, cfg)
    return [Word(w["text"], w["start"], w["end"]) for s in segs for w in s["words"]]


# ----------------------------------------------------------------------------- providers
class FalTTS:
    name = "fal"

    def enabled(self) -> bool:
        return fal_adapter.enabled()

    def voice_for(self, lang: str | None, voice: str | None) -> str:
        voices = self.cfg["default_voices"]
        return voice or voices.get((lang or "")[:2]) or next(iter(voices.values()))

    def __init__(self, project_id: int | None = None):
        self.cfg = load_settings("audio").get("fal_tts")
        self.project_id = project_id

    def model(self) -> str:
        return fal_adapter.model_for("tts", self.project_id)

    def spec(self) -> dict:
        return self.cfg["models"].get(self.model()) or {}

    def supports_context(self) -> bool:
        """The endpoint takes ``previous_text`` / ``next_text`` (continuity across separately generated lines)."""
        return bool(self.spec().get("context"))

    def supports_tags(self) -> bool:
        """The model reads ElevenLabs audio tags ("[excited]") as directions."""
        return bool(self.spec().get("tags"))

    def supports_seed(self) -> bool:
        """The endpoint takes a ``seed`` (best-of-N takes of the same read)."""
        return bool(self.spec().get("seed"))

    def estimate_usd(self, text: str) -> float | None:
        """Pre-call price of one line from fal.json pricing (None: the endpoint is not priced)."""
        from app.core.fal import estimate_cost

        model = self.model()
        arg = (self.cfg["models"].get(model) or {}).get("text_arg", "text")
        return estimate_cost(model, {arg: text}, {}, load_settings("fal").get("pricing")).get("est_cost_usd")

    def synthesize(self, text: str, dst: Path, voice: str | None = None, lang: str | None = None,
                   previous_text: str | None = None, next_text: str | None = None,
                   seed: int | None = None) -> Speech:
        """``dst`` names the voiceover file; the Fal client downloads into ``dst.parent`` and the file is moved to
        ``dst`` (keeping the provider's extension). ``previous_text`` / ``next_text`` go to endpoints that take them
        (``fal_tts.models.<m>.context``), so a line generated on its own reads as part of the script rather than as
        an isolated, robotic line. Audio tags are sent; the words are aligned to the text without them."""
        if not self.enabled():
            raise TTSUnavailable("FAL_KEY is not set: voiceover audio cannot be generated")
        model = self.model()
        spec = self.cfg["models"].get(model)
        if spec is None:
            raise TTSUnavailable(f"TTS model '{model}' has no request mapping in audio.json (fal_tts.models)")
        v = self.voice_for(lang, voice)
        args: dict = {spec["text_arg"]: text}
        if spec["family"] == "minimax":
            args["voice_setting"] = {"voice_id": v}
            args["output_format"] = "url"
        else:
            stab = (self.cfg.get("stability_by_lang") or {}).get((lang or "")[:2], self.cfg["stability"])
            args.update(voice=v, stability=stab, timestamps=bool(spec.get("timestamps")))
            if spec.get("context"):
                args.update({k: x for k, x in (("previous_text", previous_text), ("next_text", next_text)) if x})
            if spec.get("similarity_boost") is not None:
                args["similarity_boost"] = spec["similarity_boost"]
            if spec.get("seed") and seed is not None:
                args["seed"] = int(seed)
        if lang and spec.get("language_param"):
            args[spec["language_param"]] = (self.cfg["language_names"].get(lang[:2], lang)
                                            if spec["language_param"] == "language_boost" else lang[:2])
        res = fal_adapter.run(model, args, task="tts", download_dir=storage.relpath(dst.parent))
        rel = fal_adapter.audio_file(res, ("audio",))
        if not rel:
            raise TTSUnavailable(f"{model}: no audio file in the response")
        got = storage.abspath(rel)
        dst = dst.with_suffix(got.suffix or dst.suffix)
        got.replace(dst)
        ts = res.data.get("timestamps") or res.data.get("alignment") or res.data.get("normalized_alignment")
        words, source = (parse_timestamps(ts) if ts else []), "provider"
        plain = strip_tags(text)
        if words:
            words = align_words(plain, words) or words
        elif self.cfg.get("align_with_whisper_when_no_timestamps"):
            try:
                words, source = align_words(plain, whisper_words(dst, lang)), "whisper"
            except Exception:  # noqa: BLE001
                words, source = [], "none"
        else:
            source = "none"
        dur = _audio_duration(dst) or max((w.end for w in words), default=0.0)
        return Speech(dst, dur, words, v, model, source, (res.usage or {}).get("est_cost_usd"))


class ElevenLabsTTS:
    name = "elevenlabs"

    def __init__(self, client: httpx.Client | None = None):
        self.cfg = load_settings("audio").get("voiceover")
        self.client = client or httpx.Client(timeout=self.cfg["timeout_sec"])

    def enabled(self) -> bool:
        return bool(get_env().elevenlabs_api_key)

    def estimate_usd(self, text: str) -> float | None:
        return None  # direct ElevenLabs is not priced in the settings: the per-plan cap blocks it (F5c G-5)

    def synthesize(self, text: str, dst: Path, voice: str | None = None, lang: str | None = None) -> Speech:
        if not self.enabled():
            raise TTSUnavailable("ELEVENLABS_API_KEY is not set (E-4): voiceover audio cannot be generated")
        voice_id = voice or self.cfg["default_voice_id"]
        url = self.cfg["endpoint"].format(voice_id=voice_id)
        body = {"text": text, "model_id": self.cfg["model_id"]}
        if lang:
            body["language_code"] = lang[:2]
        r = self.client.post(url, params={"output_format": self.cfg["output_format"]},
                             headers={"xi-api-key": get_env().elevenlabs_api_key, "Content-Type": "application/json"},
                             json=body)
        r.raise_for_status()
        res = r.json()
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(base64.b64decode(res["audio_base64"]))
        al = res.get("alignment") or res.get("normalized_alignment") or {}
        words = words_from_alignment(al.get("characters", []), al.get("character_start_times_seconds", []),
                                     al.get("character_end_times_seconds", []))
        dur = max((w.end for w in words), default=0.0)
        return Speech(dst, round(dur, 3), words, voice_id, self.cfg["model_id"])


def get_tts(project_id: int | None = None):
    """The configured provider if usable, else the first usable alternative, else the configured one (which then
    reports itself as disabled)."""
    vo = load_settings("audio").get("voiceover")
    order = [vo.get("provider", "fal")] + [p for p in vo.get("providers", []) if p != vo.get("provider")]
    built = [FalTTS(project_id) if p == "fal" else ElevenLabsTTS() for p in order if p in ("fal", "elevenlabs")]
    return next((t for t in built if t.enabled()), built[0])
