"""GLM (Z.ai) multimodal provider over the OpenAI-style chat completions REST endpoint.

Accepts video (base64 data URL) and images. The API key is read from the environment and never
logged.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import time

import httpx

from app.core.llm.base import (
    AudioPart,
    ImagePart,
    LLMError,
    LLMInvalidOutput,
    LLMResult,
    LLMUnavailable,
    LLMUnsupportedInput,
    Part,
    TextPart,
    VideoPart,
    archive_call,
    describe_parts,
    extract_json,
)


def _data_url(path, default_mime: str) -> str:
    mime = mimetypes.guess_type(str(path))[0] or default_mime
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


class GLMProvider:
    name = "glm"

    def __init__(self, api_key: str, model: str, endpoint: str, temperature: float = 0.1, thinking: bool = True,
                 timeout: float = 600.0, max_retries: int = 2, json_mode: bool = True,
                 retry_backoff_sec: float = 3.0):
        if not api_key:
            raise LLMUnavailable("GLM_API_KEY is not set", kind="missing_key")
        self._json_mode = json_mode
        self._key = api_key
        self._model = model
        self._endpoint = endpoint
        self._temperature = temperature
        self._thinking = thinking
        self._timeout = timeout
        self._retries = max_retries
        self._backoff = retry_backoff_sec

    def model_id(self) -> str:
        return self._model

    def supports_video(self) -> bool:
        return True

    def _content(self, parts: list[Part]) -> list[dict]:
        out: list[dict] = []
        for p in parts:
            if isinstance(p, AudioPart):
                raise LLMUnsupportedInput("GLM vision models do not accept audio input")
            if isinstance(p, TextPart):
                out.append({"type": "text", "text": p.text})
            elif isinstance(p, VideoPart):
                if p.label:
                    out.append({"type": "text", "text": p.label})
                out.append({"type": "video_url", "video_url": {"url": _data_url(p.path, "video/mp4")}})
            elif isinstance(p, ImagePart):
                if p.label:
                    out.append({"type": "text", "text": p.label})
                out.append({"type": "image_url", "image_url": {"url": _data_url(p.path, "image/jpeg")}})
        return out

    def complete_json(self, *, system: str, parts: list[Part], schema: dict, max_tokens: int = 8000,
                      task: str = "", history: list[tuple[str, str]] | None = None) -> LLMResult:
        # GLM vision models follow instructions in the user turn far more reliably than a system
        # message when video is attached, so the instruction and schema travel with the media.
        schema_text = ("Return only one JSON object that validates against this JSON schema "
                       "(no prose, no markdown):\n" + json.dumps(schema, ensure_ascii=False))
        content = [{"type": "text", "text": system}, *self._content(parts), {"type": "text", "text": schema_text}]
        messages: list[dict] = [{"role": "user", "content": content}]
        for assistant_text, correction in history or []:
            messages.append({"role": "assistant", "content": assistant_text})
            messages.append({"role": "user", "content": correction})
        body = {"model": self._model, "messages": messages, "max_tokens": max_tokens,
                "temperature": self._temperature,
                "thinking": {"type": "enabled" if self._thinking else "disabled"}}
        if self._json_mode:
            body["response_format"] = {"type": "json_object"}
        last_err: Exception | None = None
        for attempt in range(self._retries + 1):
            try:
                r = httpx.post(self._endpoint, json=body, timeout=self._timeout,
                               headers={"Authorization": f"Bearer {self._key}"})
                if r.status_code in (429, 500, 502, 503, 504) and attempt < self._retries:
                    time.sleep(2 ** attempt * self._backoff)
                    continue
                if r.status_code == 429:
                    raise LLMUnavailable(f"GLM rate-limited (HTTP 429): {r.text[:300]}", kind="rate_limited")
                if r.status_code in (401, 403):
                    raise LLMUnavailable(f"GLM rejected the key (HTTP {r.status_code})", kind="auth")
                if r.status_code >= 500:
                    raise LLMUnavailable(f"GLM HTTP {r.status_code}: {r.text[:300]}", kind="unreachable")
                if r.status_code == 400 and ('"1214"' in r.text or "not supported at the same time" in r.text):
                    # GLM-4.5V rejects video and images in one request
                    raise LLMUnsupportedInput(f"GLM does not accept video and images together: {r.text[:300]}")
                if r.status_code != 200:
                    raise LLMError(f"GLM HTTP {r.status_code}: {r.text[:500]}")
                payload = r.json()
                break
            except httpx.HTTPError as e:  # network errors are retried
                last_err = e
                if attempt == self._retries:
                    raise LLMUnavailable(f"GLM request failed: {e}", kind="unreachable") from e
                time.sleep(2 ** attempt * self._backoff)
        else:  # pragma: no cover
            raise LLMError(f"GLM request failed: {last_err}")
        choice = payload["choices"][0]
        text = choice["message"].get("content") or ""
        text = text.replace("<|begin_of_box|>", "").replace("<|end_of_box|>", "")
        usage = payload.get("usage", {})
        meta = {"parts": describe_parts(parts), "history_rounds": len(history or []), "max_tokens": max_tokens,
                "finish_reason": choice.get("finish_reason"), "system_chars": len(system)}
        log = archive_call(task, self.name, self._model, meta, text, usage)
        if choice.get("finish_reason") == "length":
            raise LLMInvalidOutput(f"GLM reply truncated at max_tokens={max_tokens} (log {log})")
        try:
            data = extract_json(text)
        except (LLMError, json.JSONDecodeError) as e:
            raise LLMInvalidOutput(f"GLM reply is not valid JSON: {e} (log {log})") from e
        return LLMResult(data=data, raw_text=text, model_version=payload.get("model", self._model), usage=usage,
                         log_path=log)
