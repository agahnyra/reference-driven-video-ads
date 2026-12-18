"""Provider-independent multimodal LLM interface (design F0 §7).

The model only *observes*: callers send media + an instruction + a JSON schema with fixed answer
options and get validated JSON back. Scores are never requested from the model (report §3.3.1).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from app.core import storage


@dataclass(frozen=True)
class TextPart:
    text: str


@dataclass(frozen=True)
class ImagePart:
    path: Path
    label: str = ""


@dataclass(frozen=True)
class VideoPart:
    path: Path
    label: str = ""


@dataclass(frozen=True)
class AudioPart:
    """Audio input (music, voiceover). Only providers whose ``supports_audio()`` is true accept it."""
    path: Path
    label: str = ""


Part = TextPart | ImagePart | VideoPart | AudioPart


@dataclass
class LLMResult:
    data: dict
    raw_text: str
    model_version: str
    usage: dict = field(default_factory=dict)
    log_path: str | None = None


class LLMError(RuntimeError):
    """Any provider failure. The router (``app.core.llm.router``) classifies it to decide whether to skip
    the provider and continue with the next one."""

    kind = "error"


class LLMUnavailable(LLMError):
    """The provider cannot be used right now: missing key, unreachable, rate-limited, quota exhausted."""

    def __init__(self, message: str, kind: str = "unreachable", retry_after: float | None = None):
        super().__init__(message)
        self.kind = kind  # missing_key | unreachable | rate_limited | auth | cooling_down
        self.retry_after = retry_after  # seconds the provider asked us to wait (quota), if known


class LLMUnsupportedInput(LLMError):
    """The request contains a part type (video, audio) the provider/model does not accept."""

    kind = "unsupported_input"


class LLMInvalidOutput(LLMError):
    """The reply is truncated, refused or is not valid JSON."""

    kind = "invalid_output"


class LLMProvider(Protocol):
    name: str

    def model_id(self) -> str: ...

    def supports_video(self) -> bool: ...

    # Optional: providers without this method are treated as not accepting AudioPart.
    # def supports_audio(self) -> bool: ...

    def complete_json(self, *, system: str, parts: list[Part], schema: dict, max_tokens: int = 8000,
                      task: str = "", history: list[tuple[str, str]] | None = None) -> LLMResult:
        """Return validated-as-JSON output. ``history`` holds (previous assistant reply, correction
        message) pairs for the correction rounds (T3.5: at most two)."""
        ...


def extract_json(text: str) -> dict:
    """Parse the first top-level JSON object in a model reply (tolerates ```json fences)."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    start = t.find("{")
    if start < 0:
        raise LLMError("no JSON object in model reply")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(t)):
        ch = t[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(t[start:i + 1])
    raise LLMError("unterminated JSON object in model reply")


def archive_call(task: str, provider: str, model: str, request_meta: dict, raw_text: str,
                 usage: dict) -> str:
    """Store every call for traceability (R8). Returns the storage-relative path."""
    payload = {"task": task, "provider": provider, "model": model, "request": request_meta,
               "response_text": raw_text, "usage": usage, "ts": time.time()}
    digest = hashlib.sha256(json.dumps(request_meta, sort_keys=True, default=str).encode()).hexdigest()[:16]
    rel = f"llm_logs/{task or 'misc'}/{int(time.time())}_{digest}.json"
    p = storage.abspath(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return rel


def supports_audio(provider: Any) -> bool:
    fn = getattr(provider, "supports_audio", None)
    return bool(fn()) if callable(fn) else False


def describe_parts(parts: list[Part]) -> list[Any]:
    out: list[Any] = []
    for p in parts:
        if isinstance(p, TextPart):
            out.append({"text": p.text[:2000]})
        else:
            out.append({type(p).__name__: str(p.path), "label": p.label})
    return out
