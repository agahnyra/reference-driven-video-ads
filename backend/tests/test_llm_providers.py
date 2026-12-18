"""GLM adapter request/response handling with a mocked HTTP layer (no API cost)."""
import json

import httpx
import pytest

from app.core.llm.base import LLMError, TextPart, VideoPart
from app.core.llm.glm import GLMProvider


class _Resp:
    def __init__(self, payload, status=200):
        self.status_code, self._p = status, payload
        self.text = json.dumps(payload)

    def json(self):
        return self._p


def _payload(content, finish="stop"):
    return {"model": "glm-4.5v", "choices": [{"message": {"content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def test_instruction_travels_in_user_turn_with_json_mode(tmp_path, monkeypatch):
    sent = {}

    def fake_post(url, json=None, timeout=None, headers=None):
        sent.update(url=url, body=json, headers=headers)
        return _Resp(_payload('<|begin_of_box|>{"clips": []}<|end_of_box|>'))

    monkeypatch.setattr(httpx, "post", fake_post)
    vid = tmp_path / "s.mp4"
    vid.write_bytes(b"\x00\x00")
    p = GLMProvider("k", "glm-4.5v", "https://example.invalid/v4/chat/completions")
    res = p.complete_json(system="INSTRUCTION", parts=[VideoPart(vid), TextPart("ctx")], schema={"type": "object"},
                          task="t", history=[("{}", "fix it")])
    body = sent["body"]
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    content = body["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "INSTRUCTION"}
    assert content[1]["type"] == "video_url" and content[1]["video_url"]["url"].startswith("data:video/mp4;base64,")
    assert "JSON schema" in content[-1]["text"]
    assert body["response_format"] == {"type": "json_object"}
    assert res.data == {"clips": []} and res.model_version == "glm-4.5v" and res.log_path


def test_truncated_or_prose_reply_raises(monkeypatch):
    p = GLMProvider("k", "glm-4.5v", "https://example.invalid")
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _Resp(_payload('{"clips": [', finish="length")))
    with pytest.raises(LLMError, match="truncated"):
        p.complete_json(system="s", parts=[TextPart("x")], schema={}, task="t")
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _Resp(_payload("**Shot 1:** a title card")))
    with pytest.raises(LLMError, match="not valid JSON"):
        p.complete_json(system="s", parts=[TextPart("x")], schema={}, task="t")


def test_missing_key_is_rejected():
    with pytest.raises(LLMError, match="GLM_API_KEY"):
        GLMProvider("", "glm-4.5v", "https://example.invalid")


def test_mixed_video_and_image_rejection_is_unsupported_input(monkeypatch):
    """Live finding: GLM-4.5V answers HTTP 400 code 1214 for video + images in one request."""
    from app.core.llm.base import LLMUnsupportedInput

    body = {"error": {"code": "1214", "message": "Video and image understanding are not supported at the same time"}}
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _Resp(body, status=400))
    p = GLMProvider("k", "glm-4.5v", "https://example.invalid")
    with pytest.raises(LLMUnsupportedInput):
        p.complete_json(system="s", parts=[TextPart("x")], schema={}, task="t")
