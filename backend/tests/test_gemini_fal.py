"""Gemini adapter request/response handling with a stub client, and the Fal.AI client with FakeFal (no network,
no cost). Live smoke tests run only when the key is set and RUN_LIVE_LLM=1."""
import json
import os
from types import SimpleNamespace

import pytest

from app.core.llm.base import AudioPart, ImagePart, LLMInvalidOutput, LLMUnavailable, TextPart, VideoPart

genai_types = pytest.importorskip("google.genai.types")


class _Models:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class _Files:
    def __init__(self):
        self.uploaded, self.deleted, self.polls = [], [], 0

    def upload(self, *, file, config=None):
        self.uploaded.append(file)
        return SimpleNamespace(name="files/abc", uri="https://files/abc", mime_type=config.mime_type,
                               state=SimpleNamespace(name="PROCESSING"))

    def get(self, *, name):
        self.polls += 1
        return SimpleNamespace(name=name, uri="https://files/abc", mime_type="video/mp4",
                               state=SimpleNamespace(name="ACTIVE"))

    def delete(self, *, name):
        self.deleted.append(name)


def _reply(text, finish="STOP", block=None, version="gemini-4-hydrogen-001"):
    return SimpleNamespace(
        text=text, model_version=version,
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name=finish), content=None)],
        prompt_feedback=SimpleNamespace(block_reason=SimpleNamespace(name=block) if block else None),
        usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=20, thoughts_token_count=5,
                                       total_token_count=125))


def _provider(replies, **kw):
    from app.core.llm import gemini

    client = SimpleNamespace(models=_Models(replies), files=_Files())
    monkey = kw.pop("sleep", True)
    if monkey:
        gemini.time.sleep = lambda s: None  # no waiting in tests
    return gemini.GeminiProvider("", "gemini-4-hydrogen", client=client, max_retries=kw.pop("max_retries", 0),
                                 **kw), client


def test_request_has_system_schema_media_and_history(tmp_path):
    img, aud, vid = tmp_path / "k.jpg", tmp_path / "m.mp3", tmp_path / "s.mp4"
    for p in (img, aud, vid):
        p.write_bytes(b"\x00\x01")
    prov, client = _provider([_reply('{"clips": []}')], thinking_level="low", temperature=0.2)
    assert prov.supports_video() and prov.supports_audio()
    schema = {"type": "object", "properties": {"clips": {"type": "array"}}, "required": ["clips"]}
    res = prov.complete_json(system="INSTRUCTION", parts=[ImagePart(img, "kf 1"), AudioPart(aud), VideoPart(vid),
                                                          TextPart("ctx")],
                             schema=schema, task="t", history=[("{}", "fix it")])
    call = client.models.calls[0]
    cfg = call["config"]
    assert cfg.system_instruction == "INSTRUCTION" and cfg.response_json_schema == schema
    assert cfg.response_mime_type == "application/json" and cfg.temperature == 0.2
    assert cfg.thinking_config.thinking_level is not None and cfg.store is False
    roles = [c.role for c in call["contents"]]
    assert roles == ["user", "model", "user"]
    user_parts = call["contents"][0].parts
    mimes = [p.inline_data.mime_type for p in user_parts if p.inline_data]
    assert mimes == ["image/jpeg", "audio/mpeg", "video/mp4"]
    assert user_parts[0].text == "kf 1" and user_parts[-1].text == "ctx"
    assert res.data == {"clips": []} and res.model_version == "gemini-4-hydrogen-001"
    assert res.usage["total_token_count"] == 125 and res.log_path


def test_large_media_goes_through_file_api_and_is_deleted(tmp_path):
    vid = tmp_path / "big.mp4"
    vid.write_bytes(b"\x00" * 2048)
    prov, client = _provider([_reply('{"ok": true}')], inline_max_mb=0.001)
    prov.complete_json(system="s", parts=[VideoPart(vid)], schema={}, task="t")
    part = client.models.calls[0]["contents"][0].parts[0]
    assert part.file_data.file_uri == "https://files/abc" and client.files.polls == 1
    assert client.files.deleted == ["files/abc"]


def test_truncated_blocked_and_prose_replies_are_invalid_output():
    for reply, msg in ((_reply('{"a": [', finish="MAX_TOKENS"), "truncated"),
                       (_reply("", block="SAFETY"), "blocked"),
                       (_reply("**not json**"), "not valid JSON"),
                       (_reply('{"a":1}', finish="RECITATION"), "RECITATION")):
        prov, _ = _provider([reply])
        with pytest.raises(LLMInvalidOutput, match=msg):
            prov.complete_json(system="s", parts=[TextPart("x")], schema={}, task="t")


def test_errors_are_classified_and_retried():
    from google.genai import errors

    def api_error(code, msg):
        return errors.APIError(code, {"error": {"code": code, "message": msg, "status": "X"}})

    prov, client = _provider([api_error(429, "quota"), _reply('{"ok": 1}')], max_retries=1)
    assert prov.complete_json(system="s", parts=[TextPart("x")], schema={}, task="t").data == {"ok": 1}
    assert len(client.models.calls) == 2
    prov, _ = _provider([api_error(429, "quota")], max_retries=0)
    with pytest.raises(LLMUnavailable) as ei:
        prov.complete_json(system="s", parts=[TextPart("x")], schema={}, task="t")
    assert ei.value.kind == "rate_limited"
    # a daily quota (long retryDelay) is not retried, and its wait is reported to the router
    daily = errors.APIError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                            "message": "Generate content requests per day limit exceeded on Free Tier",
                                            "details": [{"retryDelay": "64760s"}]}})
    prov, client = _provider([daily, _reply('{"never": 1}')], max_retries=3)
    with pytest.raises(LLMUnavailable) as ei:
        prov.complete_json(system="s", parts=[TextPart("x")], schema={}, task="t")
    assert len(client.models.calls) == 1 and ei.value.retry_after == 64760 and "quota exhausted" in str(ei.value)
    prov, _ = _provider([api_error(400, "API key not valid. Please pass a valid API key.")])
    with pytest.raises(LLMUnavailable) as ei:
        prov.complete_json(system="s", parts=[TextPart("x")], schema={}, task="t")
    assert ei.value.kind == "auth" and "API key not valid" not in str(ei.value)
    # a rejected response schema falls back to schema-in-instruction
    prov, client = _provider([api_error(400, "Invalid response_json_schema: too deep"), _reply('{"ok": 2}')])
    res = prov.complete_json(system="s", parts=[TextPart("x")], schema={"type": "object"}, task="t")
    assert res.data == {"ok": 2}
    second = client.models.calls[1]["config"]
    assert second.response_json_schema is None and "JSON schema" in second.system_instruction


# --------------------------------------------------------------------------- Fal.AI
def test_fake_fal_run_downloads_files_estimates_cost_and_archives(isolated_storage):
    from app.core import fal

    fake = fal.FakeFal({"cassetteai/music-generator": {"audio_file": {"url": "https://v3.fal.media/x/track.wav",
                                                                      "content_type": "audio/wav",
                                                                      "file_name": "track.wav"}}},
                       files={"cassetteai/music-generator": b"RIFFdata"}, steps=3)
    fal.set_fal_override(fake)
    fal.time.sleep = lambda s: None
    try:
        res = fal.get_fal().run("cassetteai/music-generator", {"prompt": "upbeat", "duration": 30},
                                task="music_generation", download_dir="audio/project_3/plan_1")
    finally:
        fal.set_fal_override(None)
    f = res.files[0]
    assert f.key == "audio_file" and f.local_path.endswith(".wav") and f.size == 8
    assert (isolated_storage / f.local_path).read_bytes() == b"RIFFdata"
    assert res.usage["unit"] == "minute" and res.usage["est_cost_usd"] == 0.01
    assert res.model_version == "fal:cassetteai/music-generator"
    log = json.loads((isolated_storage / res.log_path).read_text(encoding="utf-8"))
    assert log["status"] == "completed" and log["request_id"] == res.request_id and log["arguments"]["duration"] == 30
    assert fake.calls == [{"app_id": "cassetteai/music-generator", "arguments": {"prompt": "upbeat", "duration": 30}}]


def test_fal_failures_are_archived_and_typed(isolated_storage):
    from app.core import fal

    fake = fal.FakeFal({}, fail=fal.FalError("fal rate-limited", kind="rate_limited"))
    with pytest.raises(fal.FalError) as ei:
        fake.run("x/y", {"text": "hi"}, task="tts")
    assert ei.value.kind == "rate_limited"
    assert list((isolated_storage / "llm_logs" / "tts").iterdir())
    slow = fal.FakeFal({"x/y": {}}, steps=10 ** 9)
    fal.time.sleep = lambda s: None
    with pytest.raises(fal.FalError) as ei:
        slow.run("x/y", {}, task="tts", timeout_s=0.0001)
    assert ei.value.kind == "timeout"
    with pytest.raises(fal.FalError) as ei:
        fal.FalClient("")
    assert ei.value.kind == "missing_key"


def test_fal_helpers(isolated_storage, monkeypatch):
    from app.core import fal

    monkeypatch.setattr(fal, "fal_key", lambda: "")
    assert fal.enabled() is False
    fal.set_fal_override(fal.FakeFal({}, files={"": b"abc"}))
    try:
        assert fal.enabled() is True
        f = fal.download("https://v3.fal.media/x.mp3", "audio/x.mp3")
        assert (isolated_storage / "audio/x.mp3").read_bytes() == b"abc" and f.size == 3
    finally:
        fal.set_fal_override(None)

    data = {"audio": {"url": "https://a/b.mp3", "content_type": "audio/mpeg", "file_size": 3},
            "timestamps": [{"word": "hi"}], "extra": [{"url": "https://a/c.wav", "file_name": "c.wav"}]}
    assert [(f.key, f.url) for f in fal.find_files(data)] == [("audio", "https://a/b.mp3"),
                                                              ("extra[0]", "https://a/c.wav")]
    pricing = {"t": {"usd": 0.1, "unit": "1k_chars", "text_arg": "text"}}
    assert fal.estimate_cost("t", {"text": "x" * 500}, {}, pricing)["est_cost_usd"] == 0.05
    assert fal.estimate_cost("unknown", {}, {}, pricing)["est_cost_usd"] is None

    class HTTPErr(Exception):
        status_code = 429

    assert fal._classify(HTTPErr("slow down")).kind == "rate_limited"
    HTTPErr.status_code = 401
    assert fal._classify(HTTPErr("x")).kind == "auth"
    import httpx

    assert fal._classify(httpx.ConnectError("boom")).kind == "unreachable"


# --------------------------------------------------------------------------- live smoke (opt-in, only with a key)
def _live(key_attr):
    from app.core.config import get_env

    return os.environ.get("RUN_LIVE_LLM") == "1" and bool(getattr(get_env(), key_attr, ""))


@pytest.mark.live_llm
def test_live_gemini_structured_output():
    if not _live("gemini_api_key"):
        pytest.skip("GEMINI_API_KEY empty or RUN_LIVE_LLM != 1")
    from app.core.llm.registry import build_provider, task_config

    cfg = {**task_config("plan_selection"), "provider": "gemini", "model": "gemini-4-hydrogen"}
    prov = build_provider({**cfg, "thinking_level": "low"})
    schema = {"type": "object", "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}},
              "required": ["answer"], "additionalProperties": False}
    res = prov.complete_json(system="Answer the question.", parts=[TextPart("Is the sky blue on a clear day?")],
                             schema=schema, max_tokens=512, task="live_smoke")
    assert res.data["answer"] in ("yes", "no") and res.model_version


@pytest.mark.live_llm
def test_live_fal_pricing_lookup_is_free():
    if not _live("fal_key"):
        pytest.skip("FAL_KEY empty or RUN_LIVE_LLM != 1")
    from app.core.llm.health import provider_status

    row = next(r for r in provider_status(live=True) if r["provider"] == "fal")
    assert row["reachable"] is True and row["key_valid"] is True


def test_fal_bare_url_results_and_rounded_pricing():
    from app.core import fal

    files = fal.find_files({"audio": "https://cdn.example/x/track.mp3?sig=1", "lyrics": "https://example.com/page"})
    assert [(f.key, f.content_type, f.file_name) for f in files] == [("audio", "audio/mpeg", "track.mp3")]
    pricing = {"m": {"usd": 0.6, "unit": "minute_ms", "duration_arg": "music_length_ms", "round_up": True}}
    assert fal.estimate_cost("m", {"music_length_ms": 31000}, {}, pricing)["est_cost_usd"] == 0.6
    # composition plan: 18 s of sections -> one started minute (live finding)
    plan = {"composition_plan": {"sections": [{"duration_ms": 6000}, {"duration_ms": 12000}]}}
    assert fal.estimate_cost("m", plan, {}, pricing)["est_cost_usd"] == 0.6
    assert fal.estimate_cost("m", {"prompt": "x"}, {}, pricing)["est_cost_usd"] is None
