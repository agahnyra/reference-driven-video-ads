"""Gemini provider (Gemini Developer API) over the official Google Gen AI SDK (``google-genai``).

Accepts text, images, video and audio. Small media travel inline; media above ``inline_max_mb`` go
through the File API (uploaded, waited until ACTIVE, deleted after the call). Structured output uses
``response_json_schema`` (JSON Schema); if the API rejects the schema, the schema is sent in the
instruction instead and the reply is still validated by the caller (same approach as the Claude
adapter). The key comes from GEMINI_API_KEY and is never logged.
"""
from __future__ import annotations

import json
import mimetypes
import re
import time
from pathlib import Path
from typing import Any

from app.core.llm.base import (
    AudioPart,
    ImagePart,
    LLMError,
    LLMInvalidOutput,
    LLMResult,
    LLMUnavailable,
    Part,
    TextPart,
    VideoPart,
    archive_call,
    describe_parts,
    extract_json,
)

_DEFAULT_MIME = {ImagePart: "image/jpeg", VideoPart: "video/mp4", AudioPart: "audio/mpeg"}
_FILE_POLL_SEC = 2.0


def _mime(path: Path, part: Part) -> str:
    guessed = mimetypes.guess_type(str(path))[0]
    if guessed:
        return guessed
    return {".m4a": "audio/mp4", ".aac": "audio/aac", ".flac": "audio/flac", ".ogg": "audio/ogg",
            ".wav": "audio/wav", ".webm": "video/webm"}.get(path.suffix.lower(), _DEFAULT_MIME[type(part)])


class GeminiProvider:
    name = "gemini"

    def __init__(self, api_key: str, model: str, *, temperature: float | None = None,
                 thinking_level: str | None = None, thinking_budget: int | None = None,
                 inline_max_mb: float = 20, timeout_sec: float = 600, max_retries: int = 2,
                 media_resolution: str | None = None, structured: bool = True, client: Any = None,
                 file_wait_sec: float = 300, store: bool | None = False, retry_backoff_sec: float = 3.0):
        if not api_key and client is None:
            raise LLMUnavailable("GEMINI_API_KEY is not set", kind="missing_key")
        from google.genai import types  # imported lazily: only processes that use Gemini need it

        self._types = types
        if client is None:
            from google import genai

            # the SDK's own retry is switched off: one retry policy (ours, from settings) governs the waits
            client = genai.Client(api_key=api_key, http_options=types.HttpOptions(
                timeout=int(timeout_sec * 1000), retry_options=types.HttpRetryOptions(attempts=1)))
        self._client = client
        self._model = model
        self._temperature = temperature
        self._thinking_level = thinking_level
        self._thinking_budget = thinking_budget
        self._inline_max = inline_max_mb * 1024 * 1024
        self._retries = max_retries
        self._media_resolution = media_resolution
        self._structured = structured
        self._file_wait = file_wait_sec
        self._store = store
        self._backoff = retry_backoff_sec

    def model_id(self) -> str:
        return self._model

    def supports_video(self) -> bool:
        return True

    def supports_audio(self) -> bool:
        return True

    # ------------------------------------------------------------------ request building
    def _media_part(self, p: Part, uploaded: list) -> Any:
        t = self._types
        mime = _mime(p.path, p)
        if p.path.stat().st_size <= self._inline_max:
            return t.Part.from_bytes(data=p.path.read_bytes(), mime_type=mime)
        f = self._client.files.upload(file=str(p.path), config=t.UploadFileConfig(mime_type=mime))
        uploaded.append(f)
        deadline = time.monotonic() + self._file_wait
        while _state(f) == "PROCESSING":
            if time.monotonic() > deadline:
                raise LLMUnavailable(f"Gemini File API did not finish processing {p.path.name}", kind="unreachable")
            time.sleep(_FILE_POLL_SEC)
            f = self._client.files.get(name=f.name)
        if _state(f) == "FAILED":
            raise LLMError(f"Gemini File API could not process {p.path.name}")
        return t.Part.from_uri(file_uri=f.uri, mime_type=f.mime_type or mime)

    def _contents(self, parts: list[Part], history, uploaded: list) -> list:
        t = self._types
        user: list = []
        for p in parts:
            if isinstance(p, TextPart):
                user.append(t.Part.from_text(text=p.text))
            else:
                if p.label:
                    user.append(t.Part.from_text(text=p.label))
                user.append(self._media_part(p, uploaded))
        contents = [t.Content(role="user", parts=user)]
        for assistant_text, correction in history or []:
            contents.append(t.Content(role="model", parts=[t.Part.from_text(text=assistant_text)]))
            contents.append(t.Content(role="user", parts=[t.Part.from_text(text=correction)]))
        return contents

    def _config(self, system: str, schema: dict, max_tokens: int, structured: bool):
        t = self._types
        kw: dict = {"max_output_tokens": max_tokens, "response_mime_type": "application/json"}
        if structured:
            kw["system_instruction"] = system
            kw["response_json_schema"] = schema
        else:
            kw["system_instruction"] = (system + "\n\nReturn only one JSON object that validates against this "
                                        "JSON schema:\n" + json.dumps(schema, ensure_ascii=False))
        if self._temperature is not None:
            kw["temperature"] = self._temperature
        if self._thinking_level or self._thinking_budget is not None:
            tk: dict = {}
            if self._thinking_level:
                tk["thinking_level"] = self._thinking_level
            if self._thinking_budget is not None:
                tk["thinking_budget"] = self._thinking_budget
            kw["thinking_config"] = t.ThinkingConfig(**tk)
        if self._media_resolution:
            kw["media_resolution"] = self._media_resolution
        if self._store is not None and "store" in getattr(t.GenerateContentConfig, "model_fields", {}):
            kw["store"] = self._store  # paid-tier request logging off by default (KVKK)
        return t.GenerateContentConfig(**kw)

    # ------------------------------------------------------------------ call
    def _generate(self, contents, config):
        from google.genai import errors

        for attempt in range(self._retries + 1):
            try:
                return self._client.models.generate_content(model=self._model, contents=contents, config=config)
            except errors.APIError as e:
                code = getattr(e, "code", None) or 0
                retryable = code == 429 or code >= 500
                wait = _retry_after(e)
                if wait is not None and wait > self._backoff * 2 ** self._retries:
                    retryable = False  # e.g. a daily quota: waiting here would only block the job
                if retryable and attempt < self._retries:
                    time.sleep(2 ** attempt * self._backoff)
                    continue
                raise _classify(e, code) from e
            except Exception as e:  # httpx / network errors
                if not _is_network_error(e):
                    raise
                if attempt < self._retries:
                    time.sleep(2 ** attempt * self._backoff)
                    continue
                raise LLMUnavailable(f"Gemini unreachable: {type(e).__name__}: {e}", kind="unreachable") from e
        raise AssertionError("unreachable")  # pragma: no cover

    def complete_json(self, *, system: str, parts: list[Part], schema: dict, max_tokens: int = 8000,
                      task: str = "", history: list[tuple[str, str]] | None = None) -> LLMResult:
        uploaded: list = []
        try:
            contents = self._contents(parts, history, uploaded)
            structured = self._structured
            try:
                resp = self._generate(contents, self._config(system, schema, max_tokens, structured))
            except _SchemaRejected:
                structured = False
                resp = self._generate(contents, self._config(system, schema, max_tokens, structured))
        finally:
            for f in uploaded:
                try:
                    self._client.files.delete(name=f.name)
                except Exception:  # cleanup is best effort; files expire after 48 h anyway
                    pass
        cand = (getattr(resp, "candidates", None) or [None])[0]
        finish = _enum_name(getattr(cand, "finish_reason", None)) if cand is not None else None
        block = _enum_name(getattr(getattr(resp, "prompt_feedback", None), "block_reason", None))
        text = _text(resp)
        um = getattr(resp, "usage_metadata", None)
        usage = {k: getattr(um, k, None) for k in ("prompt_token_count", "candidates_token_count",
                                                   "thoughts_token_count", "total_token_count")} if um else {}
        usage = {k: v for k, v in usage.items() if v is not None}
        model_version = getattr(resp, "model_version", None) or self._model
        meta = {"parts": describe_parts(parts), "history_rounds": len(history or []), "max_tokens": max_tokens,
                "finish_reason": finish, "block_reason": block, "structured_output": structured,
                "uploaded_files": len(uploaded)}
        log = archive_call(task, self.name, self._model, meta, text, usage)
        if block:
            raise LLMInvalidOutput(f"Gemini blocked the prompt ({block}) (log {log})")
        if finish == "MAX_TOKENS":
            raise LLMInvalidOutput(f"Gemini reply truncated at max_tokens={max_tokens} (log {log})")
        if finish and finish not in ("STOP", "FINISH_REASON_UNSPECIFIED"):
            raise LLMInvalidOutput(f"Gemini stopped with {finish} (log {log})")
        try:
            data = extract_json(text)
        except (LLMError, json.JSONDecodeError) as e:
            raise LLMInvalidOutput(f"Gemini reply is not valid JSON: {e} (log {log})") from e
        return LLMResult(data=data, raw_text=text, model_version=model_version, usage=usage, log_path=log)


class _SchemaRejected(LLMError):
    pass


def _retry_after(e: Exception) -> float | None:
    """Seconds from the RetryInfo detail of a 429 (``"retryDelay": "64760s"``), if present."""
    m = re.search(r"retryDelay['\"]?\s*:\s*['\"]([\d.]+)s", str(e))
    return float(m.group(1)) if m else None


def _classify(e: Exception, code: int) -> LLMError:
    msg = str(e)
    low = msg.lower()
    if code == 429:
        quota = "per day" in low or "perday" in low or "free_tier" in low
        return LLMUnavailable(f"Gemini {'quota exhausted' if quota else 'rate-limited'}: {msg[:300]}",
                              kind="rate_limited", retry_after=_retry_after(e))
    if code in (401, 403) or "api key not valid" in low or "api_key_invalid" in low:
        return LLMUnavailable("Gemini rejected the key", kind="auth")
    if code >= 500:
        return LLMUnavailable(f"Gemini server error {code}: {msg[:300]}", kind="unreachable")
    if code == 400 and ("schema" in low or "response_json_schema" in low):
        return _SchemaRejected(f"Gemini rejected the response schema: {msg[:300]}")
    return LLMError(f"Gemini request rejected ({code}): {msg[:500]}")


def _is_network_error(e: Exception) -> bool:
    try:
        import httpx

        if isinstance(e, httpx.HTTPError):
            return True
    except ImportError:  # pragma: no cover
        pass
    return isinstance(e, ConnectionError | TimeoutError)


def _enum_name(v: Any) -> str | None:
    if v is None:
        return None
    return getattr(v, "name", None) or str(v)


def _state(f: Any) -> str:
    return _enum_name(getattr(f, "state", None)) or "ACTIVE"


def _text(resp: Any) -> str:
    try:
        t = resp.text
    except Exception:  # .text raises/warns when the candidate has no text parts
        t = None
    if t:
        return t
    cand = (getattr(resp, "candidates", None) or [None])[0]
    parts = getattr(getattr(cand, "content", None), "parts", None) or []
    return "".join(getattr(p, "text", "") or "" for p in parts if not getattr(p, "thought", False))
