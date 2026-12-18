"""Claude provider (images + text; report §3.3.1 keyframe mode). Uses the official Anthropic SDK with
structured outputs (output_config.format) and streaming for long outputs."""
from __future__ import annotations

import base64
import json
import mimetypes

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


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str, model: str, effort: str = "medium", structured: bool = True):
        if not api_key:
            raise LLMUnavailable("ANTHROPIC_API_KEY is not set", kind="missing_key")
        import anthropic  # imported lazily so the API process does not need it

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model
        self._effort = effort
        self._structured = structured

    def model_id(self) -> str:
        return self._model

    def supports_video(self) -> bool:
        return False

    @staticmethod
    def _content(parts: list[Part]) -> list[dict]:
        out: list[dict] = []
        for p in parts:
            if isinstance(p, TextPart):
                out.append({"type": "text", "text": p.text})
            elif isinstance(p, ImagePart):
                if p.label:
                    out.append({"type": "text", "text": p.label})
                mime = mimetypes.guess_type(str(p.path))[0] or "image/jpeg"
                out.append({"type": "image", "source": {"type": "base64", "media_type": mime,
                                                        "data": base64.standard_b64encode(p.path.read_bytes())
                                                        .decode("utf-8")}})
            elif isinstance(p, VideoPart):
                raise LLMUnsupportedInput("Claude does not accept video input; use keyframes (report §3.3.1)")
            elif isinstance(p, AudioPart):
                raise LLMUnsupportedInput("Claude does not accept audio input")
        return out

    def complete_json(self, *, system: str, parts: list[Part], schema: dict, max_tokens: int = 8000,
                      task: str = "", history: list[tuple[str, str]] | None = None) -> LLMResult:
        messages: list[dict] = [{"role": "user", "content": self._content(parts)}]
        for assistant_text, correction in history or []:
            messages.append({"role": "assistant", "content": assistant_text})
            messages.append({"role": "user", "content": correction})
        import anthropic

        def call(structured: bool):
            output_config: dict = {"effort": self._effort}
            if structured:
                output_config["format"] = {"type": "json_schema", "schema": schema}
                sys_text = system
            else:
                sys_text = system + "\n\nReturn only one JSON object that validates against this JSON schema:\n" + \
                    json.dumps(schema, ensure_ascii=False)
            with self._client.messages.stream(model=self._model, max_tokens=max_tokens, system=sys_text,
                                              messages=messages, output_config=output_config) as stream:
                return stream.get_final_message()

        structured = self._structured
        try:
            msg = call(structured)
        except anthropic.RateLimitError as e:
            raise LLMUnavailable(f"Claude rate-limited: {e}", kind="rate_limited") from e
        except anthropic.AuthenticationError as e:
            raise LLMUnavailable("Claude rejected the key", kind="auth") from e
        except (anthropic.APIConnectionError, anthropic.InternalServerError) as e:
            raise LLMUnavailable(f"Claude unreachable: {e}", kind="unreachable") from e
        except anthropic.BadRequestError as e:
            # Large enum-heavy schemas can exceed the structured-output grammar limit; the answer is
            # validated by our own schema check anyway, so fall back to schema-in-prompt.
            if not structured or "grammar" not in str(e):
                raise LLMError(f"Claude request rejected: {e}") from e
            structured = False
            msg = call(False)
        text = "".join(b.text for b in msg.content if b.type == "text")
        usage = {"input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens}
        meta = {"parts": describe_parts(parts), "history_rounds": len(history or []), "max_tokens": max_tokens,
                "stop_reason": msg.stop_reason, "structured_output": structured}
        log = archive_call(task, self.name, self._model, meta, text, usage)
        if msg.stop_reason == "refusal":
            raise LLMInvalidOutput(f"Claude refused the request (log {log})")
        if msg.stop_reason == "max_tokens":
            raise LLMInvalidOutput(f"Claude reply truncated at max_tokens={max_tokens} (log {log})")
        try:
            data = extract_json(text)
        except (LLMError, json.JSONDecodeError) as e:
            raise LLMInvalidOutput(f"Claude reply is not valid JSON: {e} (log {log})") from e
        return LLMResult(data=data, raw_text=text, model_version=msg.model, usage=usage, log_path=log)
