"""Deterministic fake providers for tests: canned responses registered per task.

``FakeProvider(name="gemini", ...)`` stands in for any provider in routing tests; ``fail`` makes it raise
(e.g. ``LLMUnavailable("no key", kind="missing_key")``) so skip/fallback paths can be tested without
network access. ``FakeGemini`` is the Gemini stand-in (video + audio input).
"""
from __future__ import annotations

import json
from collections.abc import Callable

from app.core.llm.base import AudioPart, LLMError, LLMResult, LLMUnsupportedInput, Part, VideoPart

Responder = Callable[[str, list[Part], dict], dict]


class FakeProvider:
    def __init__(self, responders: dict[str, Responder | list[dict]] | None = None, video: bool = True, *,
                 name: str = "fake", model: str = "fake-model-1", audio: bool = False,
                 fail: LLMError | None = None):
        self.name = name
        self.responders = responders or {}
        self.calls: list[dict] = []
        self._video = video
        self._audio = audio
        self._model = model
        self.fail = fail

    def model_id(self) -> str:
        return self._model

    def supports_video(self) -> bool:
        return self._video

    def supports_audio(self) -> bool:
        return self._audio

    def complete_json(self, *, system: str, parts: list[Part], schema: dict, max_tokens: int = 8000,
                      task: str = "", history: list[tuple[str, str]] | None = None) -> LLMResult:
        self.calls.append({"task": task, "system": system, "parts": parts, "history": list(history or [])})
        if self.fail is not None:
            raise self.fail
        if any(isinstance(p, AudioPart) for p in parts) and not self._audio:
            raise LLMUnsupportedInput(f"{self.name} does not accept audio input")
        if any(isinstance(p, VideoPart) for p in parts) and not self._video:
            raise LLMUnsupportedInput(f"{self.name} does not accept video input")
        r = self.responders.get(task)
        if r is None:
            raise KeyError(f"FakeProvider has no responder for task '{task}'")
        if isinstance(r, list):
            data = r.pop(0) if len(r) > 1 else r[0]
        else:
            data = r(system, parts, schema)
        return LLMResult(data=data, raw_text=json.dumps(data), model_version=self.model_id())


class FakeGemini(FakeProvider):
    def __init__(self, responders: dict[str, Responder | list[dict]] | None = None, *,
                 model: str = "gemini-fake", fail: LLMError | None = None):
        super().__init__(responders, video=True, name="gemini", model=model, audio=True, fail=fail)
